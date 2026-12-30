//! Model 9 paired frozen-state query compilation contract. The original
//! training/chart assignment is inherited; the two evaluator operators are
//! measured on the very same immutable source state and Development panel.
//! These are FrozenNative graph relevance requests, not a population law or
//! a proof of cross-world identification.
use crate::research::R;
use std::collections::{BTreeMap, BTreeSet};

pub const STEPS: [u32; 4] = [0, 8, 32, 128];
pub const REVISION: &str = "model9-frozen-support";
pub const UNIT: &str = "normalized-target";
pub const SQUARED: &str = "normalized-target-squared";
pub const ACTIONS: [&str; 2] = ["TrainingMaskSchedule", "TeacherChart"];
pub const SOURCE_ACTIONS: [(&str, &str); 2] = [
    ("TrainingMaskSchedule", "AttentionSchedule"),
    ("TeacherChart", "TeacherChart"),
];
pub const OPERATOR: [&str; 5] = [
    "EvaluationMaskSchedulePair",
    "GG",
    "LL2",
    "EvaluationMaskScheduleGG",
    "EvaluationMaskScheduleLL",
];
pub const FAMILIES: [&str; 5] = [
    "evaluation_dominant",
    "formation_dominant",
    "congruence",
    "reverse_interaction",
    "open",
];
const PAIRED: &str =
    include_str!("../../research/revision-009-candidate/graph-model9-paired-response.admg");
const CROSS: &str =
    include_str!("../../research/revision-009-candidate/graph-model9-crosschange-off.admg");

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Arm {
    GgO,
    GgN,
    LlO,
    LlN,
}
pub const ARMS: [Arm; 4] = [Arm::GgO, Arm::GgN, Arm::LlO, Arm::LlN];
impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Self::GgO => "gg.original",
            Self::GgN => "gg.novel",
            Self::LlO => "ll2.original",
            Self::LlN => "ll2.novel",
        }
    }
    pub fn is_gg(self) -> bool {
        matches!(self, Self::GgO | Self::GgN)
    }
    pub fn chart(self) -> &'static str {
        if matches!(self, Self::GgO | Self::LlO) {
            "O"
        } else {
            "N"
        }
    }
    pub fn actions(self) -> [(&'static str, &'static str); 2] {
        [
            (ACTIONS[0], if self.is_gg() { "GG" } else { "LL2" }),
            (ACTIONS[1], self.chart()),
        ]
    }
}
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Coordinate {
    pub metric: String,
    pub unit: &'static str,
    pub slot: u32,
}
impl Coordinate {
    pub fn new(metric: impl Into<String>, unit: &'static str, slot: u32) -> Self {
        Self {
            metric: metric.into(),
            unit,
            slot,
        }
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Measurement {
    pub vertex: String,
    pub coordinate: Coordinate,
}
fn measured(
    vertex: impl Into<String>,
    metric: impl Into<String>,
    unit: &'static str,
    slot: u32,
) -> Measurement {
    Measurement {
        vertex: vertex.into(),
        coordinate: Coordinate::new(metric, unit, slot),
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Contrast {
    pub name: String,
    pub measurement: Measurement,
    pub terms: Vec<(Arm, i64)>,
}
#[derive(Clone, Debug)]
pub struct QueryContract {
    pub name: String,
    pub graph: String,
    pub vertices: BTreeSet<String>,
    pub outcomes: Vec<Measurement>,
    pub contrasts: Vec<Contrast>,
    pub guards: Vec<Measurement>,
    pub resources: Vec<Measurement>,
    pub validation: BTreeSet<String>,
    // Context-specific named action and measurement registries, so a
    // different clock or two-clock functional is never a tacit alias.
    pub context: String,
}
#[derive(Clone, Debug, Default)]
struct Graph {
    vertices: BTreeSet<String>,
    arrows: BTreeSet<(String, String)>,
}
impl Graph {
    fn parse(source: &str) -> R<Self> {
        let mut graph = Self::default();
        for line in source.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<_> = line.split_whitespace().collect();
            match fields.as_slice() {
                ["vertices", vertices @ ..]
                    if !vertices.is_empty() && graph.vertices.is_empty() =>
                {
                    for v in vertices {
                        if !graph.vertices.insert((*v).into()) {
                            return Err("duplicate vertex".into());
                        }
                    }
                }
                ["arrow", from, to] => {
                    if !graph.vertices.contains(*from)
                        || !graph.vertices.contains(*to)
                        || *from == *to
                        || !graph.arrows.insert(((*from).into(), (*to).into()))
                    {
                        return Err("invalid or duplicate graph edge".into());
                    }
                }
                _ => return Err("invalid frozen graph declaration".into()),
            }
        }
        graph.validate()?;
        Ok(graph)
    }
    fn add(&mut self, vertex: &str, parents: &[&str]) -> R<()> {
        if !self.vertices.insert(vertex.into())
            || parents.iter().any(|p| !self.vertices.contains(*p))
        {
            return Err("frozen graph new vertex or parent invalid".into());
        }
        for parent in parents {
            self.arrows.insert(((*parent).into(), vertex.into()));
        }
        Ok(())
    }
    fn rename(&mut self, names: &BTreeMap<String, String>) -> R<()> {
        let f = |x: &String| names.get(x).cloned().unwrap_or_else(|| x.clone());
        let next: BTreeSet<_> = self.vertices.iter().map(f).collect();
        if next.len() != self.vertices.len() {
            return Err("clocked graph alias".into());
        }
        self.arrows = self
            .arrows
            .iter()
            .map(|(from, to)| (f(from), f(to)))
            .collect();
        self.vertices = next;
        Ok(())
    }
    fn validate(&self) -> R<()> {
        // This is the actual bounded compiled query profile, not a global
        // ontology cap. Oversize or cyclic projections are refused, never
        // truncated. Full native stencil remains separately preserved.
        if self.vertices.is_empty() || self.vertices.len() > 128 || self.arrows.len() > 4096 {
            return Err("frozen query exceeds compiler profile".into());
        }
        let mut incoming = self
            .vertices
            .iter()
            .map(|v| (v.clone(), 0usize))
            .collect::<BTreeMap<_, _>>();
        for (f, t) in &self.arrows {
            if !self.vertices.contains(f) || f == t {
                return Err("invalid graph edge".into());
            }
            *incoming.get_mut(t).ok_or("missing graph endpoint")? += 1;
        }
        let mut ready: BTreeSet<_> = incoming
            .iter()
            .filter(|(_, n)| **n == 0)
            .map(|(v, _)| v.clone())
            .collect();
        let mut visited = 0;
        while let Some(v) = ready.pop_first() {
            visited += 1;
            for (f, t) in &self.arrows {
                if f == &v {
                    let n = incoming.get_mut(t).ok_or("missing graph endpoint")?;
                    *n -= 1;
                    if *n == 0 {
                        ready.insert(t.clone());
                    }
                }
            }
        }
        if visited != self.vertices.len() {
            return Err("cyclic frozen graph".into());
        }
        Ok(())
    }
    fn source(&self) -> String {
        let mut out = format!(
            "vertices {}\n",
            self.vertices.iter().cloned().collect::<Vec<_>>().join(" ")
        );
        for (from, to) in &self.arrows {
            out += &format!("arrow {from} {to}\n");
        }
        out
    }
}
const VALIDATION_BASE: [&str; 12] = [
    "ParentUnitBinding",
    "SourceEligibilityWitness",
    "SourceMaskBinding",
    "PanelIdentityWitness",
    "PriorExclusionCommitment",
    "SourceWorkWitness",
    "SupportWitnessGG",
    "SupportWitnessLL",
    "DormantBiasWitness",
    "MatchedBlockWitness",
    "T0ParityWitness",
    "GrammarAndScopeWitness",
];
const OP_GUARDS: [(&str, &str, &str); 12] = [
    ("Gram00", "gram.0.0", "dimensionless"),
    ("Gram01", "gram.0.1", "dimensionless"),
    ("Gram11", "gram.1.1", "dimensionless"),
    ("GramMin", "gram_min", "dimensionless"),
    ("GramMax", "gram_max", "dimensionless"),
    ("GramGate", "gram_gate", "boolean"),
    ("FiniteTargetPower", "target.power", SQUARED),
    ("PredictionPower", "prediction.power", SQUARED),
    ("RawForward", "raw_forward", UNIT),
    ("RawReverse", "raw_reverse", UNIT),
    ("TemplateResidual", "template.residual", SQUARED),
    ("TemplateError", "template.error", SQUARED),
];
const WORK: [(&str, &str, &str); 8] = [
    ("EvalForwardWorkGG", "work.gg.forward_macs", "mac"),
    ("EvalForwardWorkLL", "work.ll.forward_macs", "mac"),
    ("EvalSequences", "work.eval_sequences", "sequence"),
    ("ReplaySequences", "work.replay_sequences", "sequence"),
    ("CrossSequences", "work.cross_sequences", "sequence"),
    ("EvalTokens", "work.eval_tokens", "token"),
    ("TrainUpdates", "work.train_updates", "update"),
    ("BackwardMacs", "work.backward_macs", "mac"),
];
const METRICS: [(&str, &str, &str); 3] = [
    ("OffCoeff", "off", UNIT),
    ("AlongCoeff", "along", UNIT),
    ("Y", "mse", SQUARED),
];
fn paired_contract(step: u32) -> R<QueryContract> {
    let mut g = Graph::parse(PAIRED)?;
    let mut outcomes = Vec::new();
    let mut guards = Vec::new();
    let mut resources = Vec::new();
    let mut clocked = BTreeSet::<String>::new();
    for (branch, prefix) in [("GG", "gg"), ("LL", "ll")] {
        for (name, metric, unit) in OP_GUARDS {
            let v = format!("{name}{branch}");
            if !g.vertices.contains(&v) {
                let parents = if name == "GramGate" {
                    vec!["GramGate"]
                } else if name.starts_with("Gram") {
                    vec!["Gram"]
                } else if name.starts_with("Raw") {
                    vec![if branch == "GG" {
                        "RawInnerGG"
                    } else {
                        "RawInnerLL"
                    }]
                } else {
                    vec!["FiniteTargetPower"]
                };
                g.add(&v, &parents)?;
            }
            guards.push(measured(&v, format!("{prefix}.{metric}"), unit, step));
            clocked.insert(v);
        }
        for (name, metric, unit) in METRICS {
            let v = format!("{name}{branch}");
            outcomes.push(measured(&v, format!("{prefix}.{metric}"), unit, step));
            clocked.insert(v);
        }
        for base in [
            "ForwardEval",
            "Predictions",
            "RawInner",
            "DirectionalSelectivity",
        ] {
            clocked.insert(format!("{base}{branch}"));
        }
    }
    for (name, metric, unit) in METRICS {
        let v = format!("Delta{name}");
        g.add(&v, &[&format!("{name}GG"), &format!("{name}LL")])?;
        outcomes.push(measured(&v, format!("delta.{metric}"), unit, step));
        clocked.insert(v);
    }
    for (name, metric, unit) in WORK {
        if !g.vertices.contains(name) {
            let parent = if name == "TrainUpdates" || name == "BackwardMacs" {
                "NoTrainingWorkWitness"
            } else {
                "EvalPanel"
            };
            g.add(name, &[parent])?;
        }
        resources.push(measured(name, metric, unit, step));
        clocked.insert(name.into());
    }
    g.add(
        "LlDeniedZero",
        &["EvaluationMask1LL", "EvaluationMask2LL", "ForwardEvalLL"],
    )?;
    guards.push(measured(
        "LlDeniedZero",
        "guard.ll_denied_zero",
        "boolean",
        step,
    ));
    g.add(
        "LlDeniedSlotsChecked",
        &[
            "EvaluationMask1LL",
            "EvaluationMask2LL",
            "ForwardEvalLL",
            "EvalPanel",
        ],
    )?;
    resources.push(measured(
        "LlDeniedSlotsChecked",
        "work.ll_denied_slots_checked",
        "slot",
        step,
    ));
    clocked.extend(["LlDeniedZero", "LlDeniedSlotsChecked"].map(str::to_owned));
    g.add(
        "SourceStateExact",
        &["FrozenWeights", "SourceCheckpointBinding"],
    )?;
    guards.push(measured(
        "SourceStateExact",
        "guard.source_state_exact",
        "boolean",
        step,
    ));
    guards.push(measured(
        "DiagonalReplayWitness",
        "guard.diagonal_exact",
        "boolean",
        step,
    ));
    clocked.extend(
        [
            "SourceStateExact",
            "DiagonalReplayWitness",
            "Clock",
            "FrozenWeights",
            "FrozenNonBiasWeights",
            "StoredRelativeBias",
            "StoredOptimizerMoments",
            "SourceCheckpointBinding",
            "TrainingTrajectory",
            "BiasDriftDiagnostic",
            "DerivedCaptureStatus",
            "DerivedRecordBinding",
        ]
        .map(str::to_owned),
    );
    let names = clocked
        .into_iter()
        .map(|v| (v.clone(), format!("{v}{step}")))
        .collect::<BTreeMap<_, _>>();
    g.rename(&names)?;
    let rename = |m: &mut Measurement| {
        if let Some(v) = names.get(&m.vertex) {
            m.vertex = v.clone();
        }
    };
    for m in outcomes
        .iter_mut()
        .chain(guards.iter_mut())
        .chain(resources.iter_mut())
    {
        rename(m);
    }
    let mut validation = VALIDATION_BASE
        .map(str::to_owned)
        .into_iter()
        .collect::<BTreeSet<_>>();
    for v in [
        "SourceCheckpointBinding",
        "DerivedCaptureStatus",
        "DerivedRecordBinding",
    ] {
        validation.insert(names[v].clone());
    }
    let mut contrasts = Vec::new();
    for (_, metric, _) in METRICS {
        let find = |prefix: &str| {
            outcomes
                .iter()
                .find(|m| m.coordinate.metric == format!("{prefix}.{metric}"))
                .unwrap()
                .clone()
        };
        for (chart, ga, la) in [("O", Arm::GgO, Arm::LlO), ("N", Arm::GgN, Arm::LlN)] {
            let mut add = |c: &str, prefix: &str, terms: Vec<(Arm, i64)>| {
                contrasts.push(Contrast {
                    name: format!("{c}_{chart}_{metric}_{}", step * 32),
                    measurement: find(prefix),
                    terms,
                })
            };
            add("C_GG", "gg", vec![(ga, 1)]);
            add("C_GL", "ll", vec![(ga, 1)]);
            add("C_LG", "gg", vec![(la, 1)]);
            add("C_LL", "ll", vec![(la, 1)]);
            add("V_G", "delta", vec![(ga, 1)]);
            add("V_L", "delta", vec![(la, 1)]);
            add("L_G", "gg", vec![(la, 1), (ga, -1)]);
            add("L_L", "ll", vec![(la, 1), (ga, -1)]);
            add("J", "delta", vec![(la, 1), (ga, -1)]);
        }
    }
    g.validate()?;
    Ok(QueryContract {
        name: format!("PairedResponse{step}"),
        graph: g.source(),
        vertices: g.vertices,
        outcomes,
        contrasts,
        guards,
        resources,
        validation,
        context: format!("frozen-pair-step-{step}"),
    })
}
fn cross_contract() -> R<QueryContract> {
    let mut g = Graph::parse(CROSS)?;
    g.rename(&BTreeMap::from([(
        "CrossChangeOff".into(),
        "CrossChangeOff128".into(),
    )]))?;
    let mut guards = Vec::new();
    let mut resources = Vec::new();
    for (branch, mask1, mask2, forward0, forward128) in [
        (
            "GG",
            "EvaluationMask1GG",
            "EvaluationMask2GG",
            "ForwardEvalGG0",
            "ForwardEvalGG128",
        ),
        (
            "LL",
            "EvaluationMask1LL",
            "EvaluationMask2LL",
            "ForwardEvalLL0",
            "ForwardEvalLL128",
        ),
    ] {
        g.add(
            &format!("SupportWitness{branch}"),
            &[mask1, mask2, forward0, forward128],
        )?;
    }
    for slot in [0, 128] {
        for (branch, prefix) in [("GG", "gg"), ("LL", "ll")] {
            guards.push(measured(
                format!("OffCoeff{branch}{slot}"),
                format!("{prefix}.off"),
                UNIT,
                slot,
            ));
            let gate = format!("GramGate{branch}{slot}");
            g.add(&gate, &["GramGate"])?;
            guards.push(measured(
                gate,
                format!("{prefix}.gram_gate"),
                "boolean",
                slot,
            ));
        }
        let forward = format!("ForwardEvalLL{slot}");
        let denied = format!("LlDeniedZero{slot}");
        g.add(
            &denied,
            &["EvaluationMask1LL", "EvaluationMask2LL", &forward],
        )?;
        guards.push(measured(denied, "guard.ll_denied_zero", "boolean", slot));
        let slots = format!("LlDeniedSlotsChecked{slot}");
        g.add(
            &slots,
            &[
                "EvaluationMask1LL",
                "EvaluationMask2LL",
                &forward,
                "EvalPanel",
            ],
        )?;
        resources.push(measured(
            slots,
            "work.ll_denied_slots_checked",
            "slot",
            slot,
        ));
        let state = format!("SourceStateExact{slot}");
        let checkpoint = format!("SourceCheckpointBinding{slot}");
        g.add(&state, &[&format!("FrozenWeights{slot}"), &checkpoint])?;
        guards.push(measured(state, "guard.source_state_exact", "boolean", slot));
        let parity = format!("DiagonalExact{slot}");
        g.add(
            &parity,
            &[
                &format!("PredictionsGG{slot}"),
                &format!("PredictionsLL{slot}"),
                &checkpoint,
            ],
        )?;
        guards.push(measured(parity, "guard.diagonal_exact", "boolean", slot));
        for (name, metric, unit) in WORK {
            let v = format!("{name}{slot}");
            let parent = if name == "TrainUpdates" || name == "BackwardMacs" {
                "NoTrainingWorkWitness"
            } else if name == "EvalForwardWorkGG" || name == "EvalForwardWorkLL" {
                name
            } else {
                "EvalPanel"
            };
            g.add(&v, &[parent])?;
            resources.push(measured(v, metric, unit, slot));
        }
    }
    let outcome = measured("CrossChangeOff128", "cross_change.off", UNIT, 128);
    let contrasts = vec![
        Contrast {
            name: "Q_O_off_4096".into(),
            measurement: outcome.clone(),
            terms: vec![(Arm::GgO, 1), (Arm::LlO, -1)],
        },
        Contrast {
            name: "Q_N_off_4096".into(),
            measurement: outcome.clone(),
            terms: vec![(Arm::GgN, 1), (Arm::LlN, -1)],
        },
    ];
    let mut validation: BTreeSet<_> = VALIDATION_BASE.map(str::to_owned).into_iter().collect();
    for v in [
        "SourceCheckpointBinding0",
        "SourceCheckpointBinding128",
        "DerivedCaptureStatus",
        "DerivedRecordBinding",
    ] {
        validation.insert(v.into());
    }
    g.validate()?;
    Ok(QueryContract {
        name: "CrossChangeOff128".into(),
        graph: g.source(),
        vertices: g.vertices,
        outcomes: vec![outcome],
        contrasts,
        guards,
        resources,
        validation,
        context: "frozen-crosschange-step-0-128".into(),
    })
}
pub fn query_contracts() -> R<Vec<QueryContract>> {
    let mut result = STEPS
        .into_iter()
        .map(paired_contract)
        .collect::<R<Vec<_>>>()?;
    result.push(cross_contract()?);
    for contract in &result {
        contract.validate()?;
    }
    Ok(result)
}
impl QueryContract {
    fn validate(&self) -> R<()> {
        if self.outcomes.is_empty() || self.contrasts.is_empty() {
            return Err("empty compiled frozen query".into());
        }
        let mut bound = BTreeMap::<String, Coordinate>::new();
        let mut inverse = BTreeMap::<Coordinate, String>::new();
        for m in self
            .outcomes
            .iter()
            .chain(self.guards.iter())
            .chain(self.resources.iter())
        {
            if !self.vertices.contains(&m.vertex)
                || bound
                    .insert(m.vertex.clone(), m.coordinate.clone())
                    .is_some()
                || inverse
                    .insert(m.coordinate.clone(), m.vertex.clone())
                    .is_some()
            {
                return Err("duplicate or absent frozen measurement coordinate".into());
            }
        }
        if self
            .validation
            .iter()
            .any(|v| !self.vertices.contains(v) || bound.contains_key(v))
        {
            return Err("frozen external witness root absent or aliases measurement".into());
        }
        let mut seen = BTreeSet::new();
        for c in &self.contrasts {
            if !seen.insert(c.name.clone()) || !self.outcomes.contains(&c.measurement) {
                return Err("invalid frozen contrast".into());
            }
        }
        Ok(())
    }
    pub fn action_tag(&self, vertex: &str) -> u8 {
        if ACTIONS.contains(&vertex) {
            0
        } else if matches!(
            vertex,
            "EvaluationMaskSchedulePair"
                | "EvaluationMaskScheduleGG"
                | "EvaluationMaskScheduleLL"
                | "ArchitectureRelation"
                | "CueDirection"
                | "CueMagnitude"
                | "GeneratorVersion"
                | "InputLaw"
                | "LabelNoise"
                | "LossObjective"
                | "NormPolicy"
                | "OptimizerPolicy"
                | "OrbitPartition"
                | "OrderPolicy"
                | "PositionParameterMap"
                | "RingGeometry"
                | "ShapeProfile"
                | "GroupAction"
        ) {
            1
        } else {
            2
        }
    }
    pub fn observation_tag(&self, vertex: &str) -> u8 {
        if self
            .outcomes
            .iter()
            .chain(&self.guards)
            .chain(&self.resources)
            .any(|m| m.vertex == vertex)
        {
            1
        } else {
            2
        }
    }
    pub fn outcome_names(&self) -> Vec<String> {
        self.outcomes.iter().map(|m| m.vertex.clone()).collect()
    }
    pub fn scope_text(&self) -> String {
        fn csv<I: IntoIterator<Item = String>>(iter: I) -> String {
            let set = iter.into_iter().collect::<BTreeSet<_>>();
            if set.is_empty() {
                "-".into()
            } else {
                set.into_iter().collect::<Vec<_>>().join(",")
            }
        }
        let mut s = format!(
            "revision {REVISION}\ncontext {}\nregime frozen-native\nguards {}\nresources {}\nvalidation {}\n",
            self.context,
            csv(self.guards.iter().map(|m| m.vertex.clone())),
            csv(self.resources.iter().map(|m| m.vertex.clone())),
            csv(self.validation.iter().cloned())
        );
        for v in &self.vertices {
            let a = match self.action_tag(v) {
                0 => "admitted",
                1 => "fixed",
                _ => "forbidden",
            };
            let o = if self.observation_tag(v) == 1 {
                "measurement"
            } else {
                "unmeasured"
            };
            s += &format!("support {v} {a} {o}\n");
        }
        s
    }
}
pub fn forecast_sign(model: &str, contrast: &str) -> Option<bool> {
    let q = matches!(contrast, "Q_O_off_4096" | "Q_N_off_4096");
    let j = matches!(contrast, "J_O_off_4096" | "J_N_off_4096");
    match model {
        "evaluation_dominant" if q => Some(true),
        "formation_dominant" if q => Some(false),
        "congruence" if j => Some(true),
        "reverse_interaction" if j => Some(false),
        _ => None,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_graph_and_coordinate_coverage() {
        let contracts = query_contracts().unwrap();
        assert_eq!(contracts.len(), 5);
        assert!(contracts.iter().all(|q| q.vertices.len() <= 128));
        let names = contracts
            .iter()
            .flat_map(|q| q.contrasts.iter().map(|c| c.name.clone()))
            .collect::<BTreeSet<_>>();
        assert_eq!(names.len(), 218);
        assert_eq!(
            contracts.iter().map(|q| q.contrasts.len()).sum::<usize>(),
            218
        );
        for family in FAMILIES {
            let n = names
                .iter()
                .filter(|c| forecast_sign(family, c).is_some())
                .count();
            assert_eq!(n, if family == "open" { 0 } else { 2 });
        }
        assert!(
            contracts
                .iter()
                .all(|q| q.scope_text().contains("regime frozen-native"))
        );
    }
    #[test]
    fn q_is_cross_time_and_j_is_same_clock_signed() {
        let q = query_contracts().unwrap();
        let q = q.last().unwrap();
        for c in &q.contrasts {
            assert_eq!(
                c.measurement.coordinate,
                Coordinate::new("cross_change.off", UNIT, 128)
            );
            assert_eq!(c.terms[0].1, 1);
            assert!(c.terms[0].0.is_gg());
            assert_eq!(c.terms[1].1, -1);
            assert!(!c.terms[1].0.is_gg());
        }
    }
}
