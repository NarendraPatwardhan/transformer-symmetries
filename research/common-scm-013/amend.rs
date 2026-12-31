//! Additive context amendment of immutable common SCM 012, not a new unrelated SCM.
//! Exact Model12 graph declarations and node identities are the input. Only new
//! anchor and factorial contexts are generated; old scopes remain unmodified.
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};
mod normalization;
#[derive(Clone, Debug, Eq, PartialEq)]
struct Node {
    role: String,
    activation: String,
    meaning: String,
}
#[derive(Clone, Default)]
struct Graph {
    nodes: BTreeMap<String, Node>,
    arrows: BTreeSet<(String, String)>,
}
impl Graph {
    fn load(base: &Path, context: &str) -> Self {
        let registry = fs::read_to_string(base.join("graphs/node-registry.tsv")).unwrap();
        let mut metadata = BTreeMap::new();
        for row in registry.lines().skip(1) {
            let fields: Vec<_> = row.splitn(5, '\t').collect();
            assert_eq!(fields.len(), 5);
            if fields[0] == context {
                metadata.insert(
                    fields[1].to_owned(),
                    Node {
                        role: fields[2].into(),
                        activation: fields[3].into(),
                        meaning: fields[4].into(),
                    },
                );
            }
        }
        let mut graph = Self::default();
        for line in fs::read_to_string(base.join(format!("graphs/{context}.admg")))
            .unwrap()
            .lines()
        {
            let f: Vec<_> = line.split_whitespace().collect();
            match f.as_slice() {
                ["vertices", names @ ..] => {
                    for name in names {
                        graph.nodes.insert(
                            name.to_string(),
                            metadata.remove(*name).expect("Model12 vertex metadata"),
                        );
                    }
                }
                ["arrow", parent, child] => graph.edge(parent, child),
                _ => panic!("malformed Model12 graph"),
            }
        }
        assert!(metadata.is_empty());
        graph.order();
        graph
    }
    fn edge(&mut self, parent: &str, child: &str) {
        assert!(
            self.nodes.contains_key(parent) && self.nodes.contains_key(child),
            "undeclared {parent}->{child}"
        );
        assert!(
            self.arrows.insert((parent.into(), child.into())),
            "duplicate {parent}->{child}"
        );
    }
    fn remove(&mut self, name: &str) {
        assert!(self.nodes.remove(name).is_some());
        self.arrows.retain(|(a, b)| a != name && b != name);
    }
    fn adjust(&mut self, name: &str, role: &str, meaning: &str) {
        let n = self.nodes.get_mut(name).expect("exact inherited identity");
        n.role = role.into();
        n.meaning = meaning.into();
    }
    fn add(&mut self, name: &str, role: &str, activation: &str, meaning: &str, parents: &[&str]) {
        assert!(
            self.nodes
                .insert(
                    name.into(),
                    Node {
                        role: role.into(),
                        activation: activation.into(),
                        meaning: meaning.into()
                    }
                )
                .is_none(),
            "duplicate {name}"
        );
        for parent in parents {
            self.edge(parent, name);
        }
    }
    fn ancestors(&self, endpoints: &[&str]) -> BTreeSet<String> {
        let mut a: BTreeSet<String> = endpoints.iter().map(|n| n.to_string()).collect();
        loop {
            let old = a.len();
            for (p, q) in &self.arrows {
                if a.contains(q) {
                    a.insert(p.clone());
                }
            }
            if old == a.len() {
                return a;
            }
        }
    }
    fn descendants(&self, source: &str) -> BTreeSet<String> {
        let mut d = BTreeSet::from([source.to_string()]);
        loop {
            let old = d.len();
            for (p, q) in &self.arrows {
                if d.contains(p) {
                    d.insert(q.clone());
                }
            }
            if old == d.len() {
                return d;
            }
        }
    }
    fn order(&self) -> Vec<String> {
        let mut done = BTreeSet::new();
        let mut result = Vec::new();
        while done.len() < self.nodes.len() {
            let next = self
                .nodes
                .keys()
                .find(|n| {
                    !done.contains(*n)
                        && self.arrows.iter().all(|(p, q)| q != *n || done.contains(p))
                })
                .expect("cycle")
                .clone();
            done.insert(next.clone());
            result.push(next)
        }
        result
    }
    fn no_path(&self, from: &str, to: &str) {
        assert!(
            !self.ancestors(&[to]).contains(from),
            "unphysical path {from}->{to}"
        );
    }
    fn edge_required(&self, from: &str, to: &str) {
        assert!(
            self.arrows.contains(&(from.into(), to.into())),
            "missing {from}->{to}"
        );
    }
    fn admg(&self) -> String {
        let mut s = format!(
            "vertices {}\n",
            self.nodes.keys().cloned().collect::<Vec<_>>().join(" ")
        );
        for (a, b) in &self.arrows {
            s.push_str(&format!("arrow {a} {b}\n"));
        }
        s
    }
}
const ACTIVE: &str = "active in this context";
fn anchor_context(mut graph: Graph, step_template: bool) -> Graph {
    graph.adjust("SiteGeometry","exogenous","Ten fixed typed sites: anchor [0,-1], eight sign payloads [x_j,0], and terminal [0,1]. Same shape in W/S/C; no position embeddings or learned relative bias.");
    graph.adjust("TerminalReadoutAccess","exogenous","Terminal query reads exactly all eight payload keys, never anchor or terminal; anchor query sees only itself. Access fixed across all assigned/frozen modes.");
    graph.adjust("LayerCount","assigned","Assigned initialized/trained 2 or 4 blocks; fixed exposure, not equal active parameters/MACs.");
    graph.remove("PrefixAnchorPolicy");
    graph.remove("NormalizedPrefixColorClass"); // earlier finite color diagnostic stays in the old context; compensated logits require a different conditional law.
    graph.add("TrainingAnchorMode","assigned",ACTIVE,"Training operator value W withheld, S single visible anchor, C same visible support plus log(prefix length) anchor score correction. The fixed ten-site shape and named initialization are identical within depth.",&[]);
    graph.edge("TrainingAnchorMode", "TrainingLayerSupport");
    graph.add("TrainingAnchorLogitMultiplicity","mechanism",ACTIVE,"On permitted anchor edges, log(j) correction for C, zero for S, absent for W. j is the payload prefix length. This changes score normalization, not Boolean support, tensor count or parameter initialization.",&["TrainingAnchorMode","SiteGeometry","TrainingLayerSupport"]);
    if step_template {
        for layer in 1..=4 {
            graph.edge(
                "TrainingAnchorLogitMultiplicity",
                &format!("ForwardTape{layer}"),
            );
        }
        return graph;
    }
    graph.edge("TrainingAnchorLogitMultiplicity", "ForwardBackwardOperator");
    graph.add("EvaluationAnchorMode","assigned",ACTIVE,"Independently chosen frozen forward operator W/S/C for every trained checkpoint. Native evaluation uses its training mode, but the complete controlled evaluation design crosses all three modes. No training-state mutation.",&[]);
    graph.edge("EvaluationAnchorMode", "EvaluationLayerSupport");
    graph.add("EvaluationAnchorLogitMultiplicity","mechanism",ACTIVE,"Frozen scoring adjustment matching the assigned evaluator mode; C adds log(j) to its allowed anchor key and uses identical Boolean support as S.",&["EvaluationAnchorMode","SiteGeometry","EvaluationLayerSupport"]);
    for layer in 1..=4 {
        graph.edge(
            "EvaluationAnchorLogitMultiplicity",
            &format!("EvalForwardTape{layer}"),
        );
    }
    graph.add("AnchorMassSpan","measurement",ACTIVE,"Average span (max−min over payload positions) of actual first-block per-head anchor probabilities on two homogeneous inputs, not an inferred attention mechanism from task accuracy.",&["EvalAttentionProbability1","EvalPanel","SiteGeometry"]);
    graph.add("NormalizedFeatureSpread","measurement",ACTIVE,"RMS variation of actual normalized payload representations entering block 2, on the two homogeneous inputs; diagnostic, not target accuracy or an independently assigned mediator.",&["EvalForwardTape2","EvalPanel","SiteGeometry"]);
    graph.add("AnchorMassGuard","guard",ACTIVE,"Check exact zero W mass, C span ≤1e−5, S nonincreasing up to numerical tolerance; a saturated head can yield negligible available mass cue.",&["AnchorMassSpan","EvalAttentionProbability1","EvaluationAnchorMode"]);
    graph.no_path("EvaluationAnchorMode", "LearnedState");
    graph.no_path("EvaluationAnchorLogitMultiplicity", "TrainingTransition");
    graph.no_path("TrainingAnchorMode", "EvaluationLayerSupport");
    graph.no_path("TrainingAnchorMode", "InitialState");
    graph.edge_required("TrainingAnchorLogitMultiplicity", "ForwardBackwardOperator");
    graph
}
/// Reuse the same layer instantiation grammar as Model12. Only the extra indexed
/// blocks and selector dependencies are added. No prefix-specific node or mask
/// policy is imported into the cyclic factorial profile.
fn extra_eval_layers(graph: &mut Graph, prefix: &Graph) {
    let families = [
        "EvaluationMask",
        "EvalLayerInput",
        "EvalForwardTape",
        "EvalAttentionProbability",
        "EvalAttentionContraction",
        "EvalLayerOutput",
    ];
    let mut names = BTreeSet::new();
    for k in [3, 4] {
        for family in families {
            names.insert(format!("{family}{k}"));
        }
    }
    for name in &names {
        let d = prefix
            .nodes
            .get(name)
            .expect("shared Model12 layer family")
            .clone();
        assert!(graph.nodes.insert(name.clone(), d).is_none());
    }
    for (from, to) in &prefix.arrows {
        if (names.contains(from) || names.contains(to))
            && graph.nodes.contains_key(from)
            && graph.nodes.contains_key(to)
        {
            graph.edge(from, to);
        }
    }
    graph.edge_required("EvalLayerOutput2", "SelectedFinalEvalState");
    graph.edge_required("EvalLayerOutput4", "SelectedFinalEvalState");
}
fn extra_training_layers(graph: &mut Graph, prefix_step: &Graph) {
    let families = [
        "TrainingMask",
        "LayerInput",
        "ForwardTape",
        "AttentionProbability",
        "AttentionContraction",
        "LayerOutput",
        "BackwardGradient",
    ];
    let mut names = BTreeSet::new();
    for k in [3, 4] {
        for family in families {
            names.insert(format!("{family}{k}"));
        }
    }
    for name in &names {
        assert!(
            graph
                .nodes
                .insert(name.clone(), prefix_step.nodes[name].clone())
                .is_none()
        );
    }
    for (from, to) in &prefix_step.arrows {
        if (names.contains(from) || names.contains(to))
            && graph.nodes.contains_key(from)
            && graph.nodes.contains_key(to)
        {
            graph.edge(from, to);
        }
    }
    graph.edge_required("LayerOutput4", "SelectedFinalTrainingState");
    graph.edge_required("BackwardGradient3", "BackwardGradient2");
    graph.edge_required("FinalHiddenGradient", "BackwardGradient4");
}
fn factorial_context(mut graph: Graph, prefix: &Graph) -> Graph {
    graph.adjust("LayerCount","assigned","Actual depth2 or depth4 of dense Ring/Absolute model: four real sequential blocks; matched shared named parameters, additional named initialization, fixed exposure.");
    graph.adjust("TeacherChart","exogenous","Fixed basis functions h_C and h_A and registered signed-lag cue; assigned broken target power is separate from the teacher basis geometry.");
    graph.add("TargetBrokenPower","assigned",ACTIVE,"Assigned population target broken-symmetry power p=.25 or .75: y=sqrt(1−p)h_C+sqrt(p)h_A. Finite assessment power P is independently measured, not imputed from p.",&[]);
    graph.edge("TargetBrokenPower", "TargetMap");
    extra_eval_layers(&mut graph, prefix);
    graph.add("CalibrationPredictedRawBenefit","measurement",ACTIVE,"Raw minus hard projection risk prediction A_cal−2B_cal from distinct calibration panel only; predicted before accessing assessment.",&["CalibrationA","CalibrationB"]);
    graph.add("CalibrationPredictionSignConsistent","measurement",ACTIVE,"Compare the prespecified calibration sign prediction against actually observed heldout raw-minus-hard risk sign; not identity on same rows.",&["CalibrationPredictedRawBenefit","RawMinusProjectedMse"]);
    graph.add("CalibrationPredictionAbsError","measurement",ACTIVE,"Absolute difference between predicted calibration raw−hard contrast and measured heldout contrast.",&["CalibrationPredictedRawBenefit","RawMinusProjectedMse"]);
    // The fold's stream is predetermined. At clock32 select exactly the prefix; at
    // clock128 the terminal LearnedState is the matching snapshot. No future parameter state causes the earlier checkpoint.
    graph.add("DiagnosticClock","exogenous",ACTIVE,"Fixed recorded diagnostic clock index 32 or 128; repeated measurement of the same training assignment, not a new independent seed unit.",&[]);
    graph.add("DiagnosticState32","state",ACTIVE,"Exact checkpoint and optimizer state at clock32: apply the same finite fold to the first 32 ordered updates only. No causal dependence on endpoint parameters.",&["InitialState","TrainingInputs","TrainingLabels","TrainingTransition"]);
    graph.add("DiagnosticCheckpoint","state",ACTIVE,"Select exact State[32] or terminal State[128] by DiagnosticClock, including parameters, moments and native training/rotation cursor. The actual trajectory is never replaced by copies.",&["DiagnosticClock","DiagnosticState32","LearnedState"]);
    graph.add("DiagnosticTrainingBatch","mechanism",ACTIVE,"First of the next two actual training-partition batches from frozen cursor; all rule copies use the same paired views and nonidentity rotations.",&["DiagnosticCheckpoint","TrainingPoolSeed","PairedRotationSeed","InputLaw","GroupAction","BatchSize"]);
    graph.add("DiagnosticAdjacentBatch","mechanism",ACTIVE,"Next distinct base-orbit diagnostic batch from the same cursor. Never used to form either copy's update gradient.",&["DiagnosticCheckpoint","TrainingPoolSeed","PairedRotationSeed","InputLaw","GroupAction","BatchSize"]);
    graph.add("DiagnosticPairOutputs","mechanism",ACTIVE,"Actual analytical frozen first-batch forward/tapes under trained network on both presented views, aligned to common coordinates.",&["DiagnosticCheckpoint","DiagnosticTrainingBatch","ArchitectureSpec","TrainingLayerSupport","GroupAction"]);
    graph.add("DiagnosticPairLabels","mechanism",ACTIVE,"Actual teacher labels on both first-batch presented views; alignment uses same assigned nonidentity rotation.",&["DiagnosticTrainingBatch","TargetMap","GroupAction"]);
    graph.add("DiagnosticAlignedOutputDerivative","mechanism",ACTIVE,"Derivative of minibatch target-aligned squared error, fitted pair coefficient α_pair. Separate component output derivative, not total supervised gradient.",&["DiagnosticPairOutputs","DiagnosticPairLabels"]);
    graph.add("DiagnosticNuisanceOutputDerivative","mechanism",ACTIVE,"Derivative of orthogonal pair nuisance residual. Orthogonal to aligned output derivative; zero-denominator handled by registered projection rule.",&["DiagnosticPairOutputs","DiagnosticPairLabels"]);
    graph.add("DiagnosticAlignedParameterGradient","measurement",ACTIVE,"Actual analytical pullback J^T of aligned-output derivative through same frozen network; native computation of separate parameter gradient, not explicit stored whole Jacobian.",&["DiagnosticAlignedOutputDerivative","DiagnosticPairOutputs","DiagnosticCheckpoint","ArchitectureSpec"]);
    graph.add("DiagnosticNuisanceParameterGradient","measurement",ACTIVE,"Actual analytical pullback J^T of nuisance derivative at same checkpoint and first diagnostic minibatch.",&["DiagnosticNuisanceOutputDerivative","DiagnosticPairOutputs","DiagnosticCheckpoint","ArchitectureSpec"]);
    graph.add("ParameterGradientCoupling","measurement",ACTIVE,"Euclidean cosine of separate actual parameter gradients, from tensor-wise dot and squared norms. Defined for nonzero norms only; not an optimizer displacement or an identified endpoint mediator.",&["DiagnosticAlignedParameterGradient","DiagnosticNuisanceParameterGradient"]);
    graph.add("DiagnosticTwinRule","assigned",ACTIVE,"Independent LOCAL copied-state step policy: λ0 versus λ.5, keeping exact checkpoint, moment state, first diagnostic batch and AdamW hyperparameters equal. Not the historical training λ assignment.",&[]);
    graph.add("DiagnosticTwinGradient","mechanism",ACTIVE,"Actual full two-view supervised + locally assigned λ nuisance gradient of first batch on exact frozen copy source. Uses complete loss, not just gradient cosine or one component.",&["DiagnosticPairOutputs","DiagnosticPairLabels","DiagnosticTwinRule","DiagnosticCheckpoint","ArchitectureSpec"]);
    graph.add("DiagnosticTwinUpdatedState","state",ACTIVE,"One actual AdamW step on cloned parameters AND moments at fixed first diagnostic batch, using the local assigned gradient; same update mechanism as common State_t→State_next, not a new permanent model.",&["DiagnosticCheckpoint","DiagnosticTwinGradient","AdamBeta1","AdamBeta2","AdamEpsilon","LearningRate","DecayPolicy","UpdateDirectionRule"]);
    graph.add("DiagnosticAdjacentPredictions","measurement",ACTIVE,"Both actual presented-view predictions on same distinct adjacent training-partition batch, after the single copied AdamW step. This is training-local, not heldout evidence.",&["DiagnosticTwinUpdatedState","DiagnosticAdjacentBatch","ArchitectureSpec","TrainingLayerSupport","GroupAction"]);
    graph.add("DiagnosticAdjacentLabels","measurement",ACTIVE,"Teacher labels on adjacent distinct training-partition batch, never used to update source copy.",&["DiagnosticAdjacentBatch","TargetMap","GroupAction"]);
    for (name, meaning) in [
        (
            "DiagnosticAdjacentAlignedError",
            "Target-aligned difference squared error in adjacent batch after the copied one-step intervention.",
        ),
        (
            "DiagnosticAdjacentU",
            "Adjacent-batch target-orthogonal pair nuisance after the copied step.",
        ),
        (
            "DiagnosticAdjacentMeanError",
            "Adjacent-batch mean-view error after the copied step.",
        ),
    ] {
        graph.add(
            name,
            "measurement",
            ACTIVE,
            meaning,
            &["DiagnosticAdjacentPredictions", "DiagnosticAdjacentLabels"],
        );
    }
    graph.add("DiagnosticWork","resource",ACTIVE,"Actual recorded diagnostic work distinct from main fit: 10 forward views ×32, 8 backward views ×32, two copy updates per clock in the paired protocol.",&["DiagnosticPairOutputs","DiagnosticAlignedParameterGradient","DiagnosticNuisanceParameterGradient","DiagnosticTwinUpdatedState","DiagnosticAdjacentPredictions","DiagnosticAdjacentBatch"]);
    graph.no_path("EvalTarget", "OutputRetentionPolicy");
    graph.no_path("EvalPanel", "CalibrationPredictedRawBenefit");
    graph.no_path("DiagnosticTwinRule", "LearnedState");
    graph.no_path("DiagnosticTwinRule", "DiagnosticCheckpoint");
    graph.no_path("DiagnosticAdjacentBatch", "DiagnosticTwinUpdatedState");
    graph.no_path("LearnedState", "DiagnosticState32");
    graph.no_path("ParameterGradientCoupling", "CalibratedRisk");
    graph.no_path("TargetBrokenPower", "TrainingInputs");
    graph
}
fn factorial_step(mut graph: Graph, prefix_step: &Graph) -> Graph {
    graph.adjust(
        "LayerCount",
        "assigned",
        "Actual two/four blocks, extended same shared training layer family.",
    );
    graph.adjust(
        "TeacherChart",
        "exogenous",
        "Fixed h_C/h_A teacher basis; assigned population broken power represented separately.",
    );
    graph.add(
        "TargetBrokenPower",
        "assigned",
        ACTIVE,
        "Assigned population broken-symmetry target power p=.25 or .75.",
        &[],
    );
    graph.edge("TargetBrokenPower", "TargetMap");
    extra_training_layers(&mut graph, prefix_step);
    graph
}
struct Query<'a> {
    name: &'a str,
    graph: &'a str,
    regime: &'a str,
    outcomes: &'a [&'a str],
    actions: &'a [&'a str],
    conditions: &'a [&'a str],
    guards: &'a [&'a str],
    resource: &'a [&'a str],
}
fn join(items: &[&str]) -> String {
    if items.is_empty() {
        "-".into()
    } else {
        items.join(",")
    }
}
fn write(path: &Path, name: &str, s: &str) {
    fs::write(path.join(name), s).unwrap()
}
fn compile(g: &Graph, q: &Query, path: &Path, cli: &Path) {
    assert!(
        g.nodes.len() <= 128,
        "{} above the compatible exact graph compiler profile: {}",
        q.name,
        g.nodes.len()
    );
    let mut scope = format!(
        "revision common-scm-013-candidate\ncontext {} structural amendment; scoped to actual completed assigned or paired-source design\nregime {}\nguards {}\nresources {}\nvalidation -\n",
        q.name,
        q.regime,
        join(q.guards),
        join(q.resource)
    );
    for (name, node) in &g.nodes {
        let action = if q.actions.contains(&name.as_str()) {
            assert_eq!(node.role, "assigned");
            assert!(!g.arrows.iter().any(|(_, b)| b == name));
            "admitted"
        } else if node.role == "exogenous" {
            "fixed"
        } else {
            "forbidden"
        };
        let support = if [q.outcomes, q.conditions, q.guards, q.resource]
            .iter()
            .any(|arr| arr.contains(&name.as_str()))
        {
            "measurement"
        } else {
            "unmeasured"
        };
        scope.push_str(&format!("support {name} {action} {support}\n"));
    }
    let filename = format!("{}.scope", q.name);
    write(path, &filename, &scope);
    let result = Command::new(cli)
        .arg("graph-compile")
        .arg(path.join(format!("{}.admg", q.graph)))
        .arg(join(q.outcomes))
        .arg(join(q.actions))
        .arg(join(q.conditions))
        .arg(path.join(&filename))
        .arg(path.join(format!("{}.compiled", q.name)))
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}: {}",
        q.name,
        String::from_utf8_lossy(&result.stderr)
    );
    write(
        path,
        &format!("{}.compile.log", q.name),
        &String::from_utf8_lossy(&result.stdout),
    );
}
/// Exact context graph obligations, using the generic closure-path proof of 012.
fn lean_cert(header: &str, graphs: &[(&str, &Graph, &[(&str, &str)])]) -> String {
    let mut proof = header
        .split("-- Topological order:")
        .next()
        .unwrap()
        .to_string();
    for (name, graph, checks) in graphs {
        let order = graph.order();
        let index: BTreeMap<&str, usize> = order
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let ident = name.replace('-', "_");
        proof.push_str(&format!("-- Topological order: {}\ndef {ident}_edges : List (Nat × Nat) := [{}]\ntheorem {ident}_acyclic_order : respects {ident}_edges = true := by native_decide\n",order.join(", "),graph.arrows.iter().map(|(a,b)|format!("({}, {})",index[a.as_str()],index[b.as_str()])).collect::<Vec<_>>().join(",")));
        for (i, (a, b)) in checks.iter().enumerate() {
            let closure = graph.descendants(a);
            assert!(!closure.contains(*b));
            proof.push_str(&format!("-- No directed path: {a} -> {b}.\ndef {ident}_reachable_{i} : List Nat := [{}]\ntheorem {ident}_closed_{i} : closed {ident}_edges {ident}_reachable_{i} = true := by native_decide\ntheorem {ident}_no_path_{i} : ¬ DirectedPath {ident}_edges {} {} := by\n  apply closed_no_path {ident}_edges {ident}_reachable_{i}\n  · native_decide\n  · native_decide\n  · exact closed_sound {ident}_edges {ident}_reachable_{i} {ident}_closed_{i}\n",closure.iter().map(|n|index[n.as_str()].to_string()).collect::<Vec<_>>().join(","),index[a],index[b]));
        }
    }
    proof
}
fn main() {
    let args: Vec<_> = env::args_os().collect();
    // Additive Q4 materialization. The original invocation, graph files and
    // Q3/Q12 certificates below remain byte-identical.
    if args.get(1).is_some_and(|arg| arg == "normalization") {
        assert_eq!(
            args.len(),
            5,
            "usage: amend normalization MODEL12 CLI NEW_OUTPUT_DIR"
        );
        normalization::run(
            &PathBuf::from(&args[2]),
            &PathBuf::from(&args[3]),
            &PathBuf::from(&args[4]),
        );
        return;
    }
    assert_eq!(
        args.len(),
        4,
        "usage: amend MODEL12-PUBLIC-DIR ALREADY-AUTHORIZED-CAUSAL-CLI NEW-OUTPUT-DIR"
    );
    let base = PathBuf::from(&args[1]);
    let cli = PathBuf::from(&args[2]);
    let path = PathBuf::from(&args[3]);
    fs::create_dir(&path).unwrap();
    let prefix = Graph::load(&base, "q3-depth");
    let prefix_step = Graph::load(&base, "q3-step-template");
    let cyclic = Graph::load(&base, "q12-selective");
    let cyclic_step = Graph::load(&base, "q12-step-template");
    assert_eq!((prefix.nodes.len(), prefix.arrows.len()), (79, 159));
    assert_eq!((cyclic.nodes.len(), cyclic.arrows.len()), (82, 159));
    let anchor = anchor_context(prefix.clone(), false);
    let anchor_step = anchor_context(prefix_step.clone(), true);
    let factorial = factorial_context(cyclic.clone(), &prefix);
    let factorial_step = factorial_step(cyclic_step.clone(), &prefix_step);
    let graphs = [
        ("q3-anchor", &prefix, &anchor),
        ("q3-anchor-step", &prefix_step, &anchor_step),
        ("q12-factorial", &cyclic, &factorial),
        ("q12-factorial-step", &cyclic_step, &factorial_step),
    ];
    let mut counts = String::from(
        "context\told_vertices\told_arrows\tnew_vertices\tnew_arrows\tadded_vertices\tremoved_vertices\tchanged_vertex_descriptions\tadded_arrows\tremoved_arrows\n",
    );
    let mut delta = String::from("context\tchange\tfirst\tsecond\n");
    let mut nodes = String::from("context\tvertex\trole\tactivation\tphysical_meaning\n");
    let mut edges = String::from("context\tfrom\tto\tdependency_type\tchild_mechanism\n");
    for (name, old, new) in graphs {
        new.order();
        let added: Vec<_> = new
            .nodes
            .keys()
            .filter(|n| !old.nodes.contains_key(*n))
            .collect();
        let removed: Vec<_> = old
            .nodes
            .keys()
            .filter(|n| !new.nodes.contains_key(*n))
            .collect();
        let changed: Vec<_> = new
            .nodes
            .keys()
            .filter(|n| old.nodes.get(*n).is_some_and(|d| d != &new.nodes[*n]))
            .collect();
        let added_edges: Vec<_> = new.arrows.difference(&old.arrows).collect();
        let removed_edges: Vec<_> = old.arrows.difference(&new.arrows).collect();
        counts.push_str(&format!(
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            old.nodes.len(),
            old.arrows.len(),
            new.nodes.len(),
            new.arrows.len(),
            added.len(),
            removed.len(),
            changed.len(),
            added_edges.len(),
            removed_edges.len()
        ));
        for (label, actual) in [
            ("add vertex", added),
            ("retire from context only", removed),
            ("change context description", changed),
        ] {
            for n in actual {
                delta.push_str(&format!("{name}\t{label}\t{n}\t-\n"));
            }
        }
        for (label, actual) in [
            ("add arrow", added_edges),
            ("remove context arrow", removed_edges),
        ] {
            for (a, b) in actual {
                delta.push_str(&format!("{name}\t{label}\t{a}\t{b}\n"));
            }
        }
        for (n, d) in &new.nodes {
            nodes.push_str(&format!(
                "{name}\t{n}\t{}\t{}\t{}\n",
                d.role, d.activation, d.meaning
            ));
        }
        for (a, b) in &new.arrows {
            let n = &new.nodes[b];
            let kind = match n.role.as_str() {
                "measurement" => "measurement dependency",
                "guard" => "validation dependency",
                "resource" => "resource accounting",
                "state" => "state recurrence or selection",
                _ => "asserted functional parent",
            };
            edges.push_str(&format!("{name}\t{a}\t{b}\t{kind}\t{}\n", n.meaning));
        }
        write(&path, &format!("{name}.admg"), &new.admg());
    }
    write(&path, "delta-counts.tsv", &counts);
    write(&path, "graph-delta.tsv", &delta);
    write(&path, "node-registry.tsv", &nodes);
    write(&path, "edge-registry.tsv", &edges);
    let queries = [
        (
            &anchor,
            Query {
                name: "anchor-joint",
                graph: "q3-anchor",
                regime: "assigned",
                outcomes: &["InteriorOrderAmplitude", "Mse"],
                actions: &["LayerCount", "TrainingAnchorMode", "EvaluationAnchorMode"],
                conditions: &[],
                guards: &[
                    "CompetenceGuard",
                    "SelectiveAddressingGuard",
                    "AnchorMassGuard",
                    "NormalizedFeatureSpread",
                ],
                resource: &["ActualWork", "ActiveParameterCount"],
            },
        ),
        (
            &anchor,
            Query {
                name: "anchor-frozen",
                graph: "q3-anchor",
                regime: "source-fork",
                outcomes: &["InteriorOrderAmplitude"],
                actions: &["EvaluationAnchorMode"],
                conditions: &["FrozenWeights", "LayerCount", "TrainingAnchorMode"],
                guards: &["AnchorMassGuard", "NormalizedFeatureSpread"],
                resource: &[],
            },
        ),
        (
            &factorial,
            Query {
                name: "factorial-total",
                graph: "q12-factorial",
                regime: "assigned",
                outcomes: &[
                    "TargetAlignedGain",
                    "OrthogonalOutputEnergy",
                    "CalibratedRisk",
                ],
                actions: &["TargetBrokenPower", "LayerCount", "SelectivePenaltyLambda"],
                conditions: &[],
                guards: &[
                    "PanelExclusion",
                    "CalibrationPredictionSignConsistent",
                    "CalibrationPredictionAbsError",
                ],
                resource: &["ActualWork", "DiagnosticWork", "ActiveParameterCount"],
            },
        ),
        (
            &factorial,
            Query {
                name: "factorial-local-twin",
                graph: "q12-factorial",
                regime: "source-fork",
                outcomes: &["DiagnosticAdjacentAlignedError", "DiagnosticAdjacentU"],
                actions: &["DiagnosticTwinRule"],
                conditions: &["DiagnosticCheckpoint", "DiagnosticClock"],
                guards: &["ParameterGradientCoupling", "DiagnosticAdjacentMeanError"],
                resource: &["DiagnosticWork"],
            },
        ),
    ];
    for (g, q) in &queries {
        compile(g, q, &path, &cli);
    }
    let header = fs::read_to_string(base.join("graphs/GraphObligations.lean")).unwrap();
    let checks = [
        (
            "q3-anchor",
            &anchor,
            &[
                ("EvaluationAnchorMode", "LearnedState"),
                ("EvaluationAnchorLogitMultiplicity", "TrainingTransition"),
                ("TrainingAnchorMode", "InitialState"),
                ("TrainingAnchorMode", "EvaluationLayerSupport"),
            ][..],
        ),
        (
            "q12-factorial",
            &factorial,
            &[
                ("EvalTarget", "OutputRetentionPolicy"),
                ("EvalPanel", "CalibrationPredictedRawBenefit"),
                ("DiagnosticTwinRule", "LearnedState"),
                ("DiagnosticTwinRule", "DiagnosticCheckpoint"),
                ("DiagnosticAdjacentBatch", "DiagnosticTwinUpdatedState"),
                ("LearnedState", "DiagnosticState32"),
                ("ParameterGradientCoupling", "CalibratedRisk"),
                ("TargetBrokenPower", "TrainingInputs"),
            ][..],
        ),
        ("q3-anchor-step", &anchor_step, &[][..]),
        ("q12-factorial-step", &factorial_step, &[][..]),
    ];
    write(
        &path,
        "AmendmentObligations.lean",
        &lean_cert(&header, &checks),
    );
    println!(
        "{counts}PASS: four new actual-context scopes; Model12 sources unchanged; asserted graph DAG and mandatory nonreachability checks."
    );
}
