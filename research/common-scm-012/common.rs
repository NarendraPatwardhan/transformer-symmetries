//! Context-indexed structural graph compiler for the existing transformer inquiry.
//! A training fold and its step stencil are two resolutions of ONE mechanism.
//! The historical native graphs remain untouched; new projections are separate candidates.
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
};
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Role {
    Assigned,
    Exogenous,
    Structural,
    State,
    Measurement,
    Guard,
    Resource,
}
impl Role {
    fn tag(self) -> &'static str {
        match self {
            Self::Assigned => "assigned",
            Self::Exogenous => "exogenous",
            Self::Structural => "mechanism",
            Self::State => "state",
            Self::Measurement => "measurement",
            Self::Guard => "guard",
            Self::Resource => "resource",
        }
    }
}
#[derive(Clone, Debug)]
struct Node {
    role: Role,
    meaning: String,
    activation: String,
}
#[derive(Clone, Default)]
struct Graph {
    nodes: BTreeMap<String, Node>,
    arrows: BTreeSet<(String, String)>,
}
impl Graph {
    fn node(&mut self, n: &str, role: Role, meaning: &str, activation: &str) {
        assert!(
            self.nodes
                .insert(
                    n.into(),
                    Node {
                        role,
                        meaning: meaning.into(),
                        activation: activation.into()
                    }
                )
                .is_none(),
            "duplicate {n}"
        );
    }
    fn edge(&mut self, a: &str, b: &str) {
        assert!(
            self.nodes.contains_key(a) && self.nodes.contains_key(b),
            "undeclared edge {a}->{b}"
        );
        assert!(
            self.arrows.insert((a.into(), b.into())),
            "duplicate edge {a}->{b}"
        );
    }
    fn mechanism(&mut self, n: &str, role: Role, meaning: &str, when: &str, parents: &[&str]) {
        self.node(n, role, meaning, when);
        for p in parents {
            self.edge(p, n);
        }
    }
    fn ancestors(&self, end: &[&str]) -> BTreeSet<String> {
        let mut a: BTreeSet<String> = end.iter().map(|x| x.to_string()).collect();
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
    fn order(&self) -> Vec<String> {
        let mut done = BTreeSet::<String>::new();
        let mut result = Vec::new();
        while done.len() < self.nodes.len() {
            let n = self
                .nodes
                .keys()
                .find(|n| {
                    !done.contains(*n)
                        && self.arrows.iter().all(|(p, q)| q != *n || done.contains(p))
                })
                .expect("directed cycle")
                .clone();
            done.insert(n.clone());
            result.push(n);
        }
        result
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
    fn parse_legacy(s: &str) -> Self {
        let mut result = Self::default();
        for line in s.lines() {
            let t = line.split_whitespace().collect::<Vec<_>>();
            match t.as_slice() {
                ["vertices", names @ ..] => {
                    for name in names {
                        result.node(name,legacy_role(name),"Historical Model11 native variable; original mechanism retained unchanged.","legacy11");
                    }
                }
                ["arrow", a, b] => result.edge(a, b),
                [] => (),
                [h, ..] if h.starts_with('#') => (),
                _ => panic!("malformed historical graph: {line}"),
            }
        }
        result
    }
    fn rename(&self, from: &str, to: &str) -> Self {
        let mut g = Self::default();
        for (n, d) in &self.nodes {
            g.node(
                if n == from { to } else { n },
                d.role,
                &d.meaning,
                &d.activation,
            );
        }
        for (a, b) in &self.arrows {
            g.edge(
                if a == from { to } else { a },
                if b == from { to } else { b },
            );
        }
        g
    }
}
fn legacy_role(n: &str) -> Role {
    if n.contains("Witness")
        || n.contains("Binding")
        || n.contains("Eligibility")
        || n.contains("CaptureStatus")
        || n.contains("Exclusion")
        || n == "GramGate"
        || n == "ActualWorkReceipt"
        || n == "PriorDerivedReceiptReference"
        || n == "PanelReusePolicy"
    {
        Role::Guard
    } else if n.contains("Work") || n.contains("AllowedPairCount") || n == "ActiveParameterCount" {
        Role::Resource
    } else {
        Role::Structural
    }
}
const ALWAYS: &str = "active in this context";
fn roots(g: &mut Graph, entries: &[(&str, Role, &str)]) {
    for (n, r, m) in entries {
        g.node(n, *r, m, ALWAYS);
    }
}
fn architecture(g: &mut Graph, depth_assigned: bool) {
    use Role::*;
    roots(
        g,
        &[
            (
                "SiteGeometry",
                Exogenous,
                "The position set, geometry and readout site: cyclic ring for Model11/Q12 or ordered payload plus terminal for NoPE. Historical name RingGeometry is an alias only.",
            ),
            (
                "LayerCount",
                if depth_assigned { Assigned } else { Exogenous },
                "Number of actual transformer blocks, controls instantiation of parameter tensors and active layer paths.",
            ),
            ("Width", Exogenous, "Hidden-vector feature dimension."),
            (
                "HeadCount",
                Exogenous,
                "Attention head partition of the hidden vector.",
            ),
            (
                "FFNWidth",
                Exogenous,
                "Pointwise feedforward intermediate dimension.",
            ),
            (
                "ArchitectureRelation",
                Exogenous,
                "Relative-position scoring family (none in NoPE, registered relation in ring profiles).",
            ),
            (
                "PositionalTying",
                Exogenous,
                "Parameter-sharing policy for positional contributions, absent in NoPE.",
            ),
            (
                "NormPolicy",
                Exogenous,
                "Per-token normalization and affine policy used by blocks.",
            ),
            (
                "TrainingMaskSchedule",
                Exogenous,
                "Ordered attention support policy for the training blocks.",
            ),
            (
                "EvaluationMaskSchedule",
                Exogenous,
                "Ordered attention support policy during frozen prediction.",
            ),
            (
                "InputLaw",
                Exogenous,
                "Payload distribution and sample-domain partition, not realized examples.",
            ),
            (
                "TeacherChart",
                Exogenous,
                "Coefficients and structural law of the experiment's supervised teacher.",
            ),
            (
                "BatchSize",
                Exogenous,
                "Number of base examples per update; Q12 includes two views per base orbit.",
            ),
            ("LearningRate", Exogenous, "Scalar optimizer learning rate."),
            ("AdamBeta1", Exogenous, "First-moment decay coefficient."),
            ("AdamBeta2", Exogenous, "Second-moment decay coefficient."),
            (
                "AdamEpsilon",
                Exogenous,
                "Adaptive denominator stabilization.",
            ),
            (
                "DecayPolicy",
                Exogenous,
                "Decoupled parameter decay rule and coefficient.",
            ),
        ],
    );
    g.mechanism(
        "TargetMap",
        Structural,
        "Deterministic teacher mapping from input and chart in the registered geometry.",
        ALWAYS,
        &["TeacherChart", "SiteGeometry"],
    );
    g.mechanism(
        "TrainingLayerSupport",
        Structural,
        "Indexed mask support (allowed query,key pairs for each active block).",
        ALWAYS,
        &["SiteGeometry", "TrainingMaskSchedule", "LayerCount"],
    );
    g.mechanism(
        "EvaluationLayerSupport",
        Structural,
        "Indexed frozen attention supports, independent of any training-mask assignment.",
        ALWAYS,
        &["SiteGeometry", "EvaluationMaskSchedule", "LayerCount"],
    );
    g.mechanism("ArchitectureSpec",Structural,"Actual layer shape, positional family, tie policy and pointwise normalization; resolves mask-independent code parameters.",ALWAYS,&["SiteGeometry","LayerCount","Width","HeadCount","FFNWidth","ArchitectureRelation","PositionalTying","NormPolicy"]);
    g.mechanism(
        "ActiveParameterCount",
        Resource,
        "Number of active named parameter elements in this actual architecture.",
        ALWAYS,
        &["ArchitectureSpec"],
    );
}
fn prefix_geometry(g: &mut Graph) {
    use Role::*;
    roots(
        g,
        &[
            (
                "TerminalReadoutAccess",
                Exogenous,
                "Every terminal query can access all eight payload keys and terminal is never a key; equal across the depth arms.",
            ),
            (
                "PrefixAnchorPolicy",
                Exogenous,
                "No anchor in measured depth calibration. Future visible/withheld/proportional anchors are possible specification values, not observed effects or currently admitted actions.",
            ),
        ],
    );
    for support in ["TrainingLayerSupport", "EvaluationLayerSupport"] {
        g.edge("TerminalReadoutAccess", support);
        g.edge("PrefixAnchorPolicy", support);
    }
    g.edge("PrefixAnchorPolicy", "ArchitectureSpec");
    g.mechanism("NormalizedPrefixColorClass",Structural,"Finite architecture-imposed upper bound on distinguishable payloads using normalized predecessor-color histograms, NOT learned attention or sufficient finite-width representation.","prefix-only diagnostic",&["SiteGeometry","LayerCount","TrainingLayerSupport","TerminalReadoutAccess","PrefixAnchorPolicy","InputLaw"]);
}
fn training_fold(g: &mut Graph, paired: bool) {
    use Role::*;
    roots(
        g,
        &[
            (
                "InitSeed",
                Exogenous,
                "Seed for named tensor initialization; shared names match across depth arms.",
            ),
            (
                "TrainingPoolSeed",
                Exogenous,
                "Seed committing the native ordered training stream.",
            ),
            (
                "RequestedUpdates",
                Exogenous,
                "Number of optimizer updates defining the finite fold.",
            ),
        ],
    );
    g.mechanism("NamedInitialTensors",State,"One initialized named parameter map; additional layers instantiate additional independent named tensors.",ALWAYS,&["InitSeed","ArchitectureSpec"]);
    g.mechanism(
        "InitialMoments",
        State,
        "Optimizer's initially zero first/second moment tensors and update clock.",
        ALWAYS,
        &["ArchitectureSpec"],
    );
    g.mechanism(
        "InitialState",
        State,
        "Parameters, moment tensors and initial data cursor.",
        ALWAYS,
        &["NamedInitialTensors", "InitialMoments"],
    );
    g.mechanism("OrderedBatchStream",Exogenous,"Full ordered stream of actual base examples; generated once from the native law, seed and fixed exposure.",ALWAYS,&["InputLaw","TrainingPoolSeed","BatchSize","RequestedUpdates"]);
    if paired {
        roots(
            g,
            &[
                (
                    "GroupAction",
                    Exogenous,
                    "C8 cyclic translations on the ring, aligning prediction and labels to the same site frame.",
                ),
                (
                    "PairedRotationSeed",
                    Exogenous,
                    "Seed for independently drawn nonidentity rotation of each base training orbit.",
                ),
                (
                    "SelectivePenaltyLambda",
                    Assigned,
                    "Actual weight of the supervised target-orthogonal output penalty: 0 sham or 0.5 selective.",
                ),
            ],
        );
        g.mechanism(
            "PairedTrainingRotation",
            Structural,
            "Nonidentity cyclic transformation assigned to each base training example.",
            ALWAYS,
            &["OrderedBatchStream", "GroupAction", "PairedRotationSeed"],
        );
        g.mechanism("TrainingInputs",Structural,"Two real input views x and g x in the ordered stream; both will be forwarded, not post-hoc transformed predictions.",ALWAYS,&["OrderedBatchStream","PairedTrainingRotation","SiteGeometry"]);
        g.mechanism(
            "TrainingLabels",
            Structural,
            "True target evaluated separately on both input views, not assumed equivariant.",
            ALWAYS,
            &["TrainingInputs", "TargetMap"],
        );
        g.mechanism("LossObjective",Structural,"Mean two-view supervised MSE + lambda times minibatch target-orthogonal squared output-difference; exact analytical gradient.",ALWAYS,&["SelectivePenaltyLambda"]);
    } else {
        g.mechanism(
            "TrainingInputs",
            Structural,
            "Actual ordered input draws used by the training fold.",
            ALWAYS,
            &["OrderedBatchStream", "SiteGeometry"],
        );
        g.mechanism(
            "TrainingLabels",
            Structural,
            "Teacher targets for the actual ordered input draws.",
            ALWAYS,
            &["TrainingInputs", "TargetMap"],
        );
        g.node(
            "LossObjective",
            Exogenous,
            "Registered supervised mean squared loss.",
            ALWAYS,
        );
    }
    g.mechanism("ForwardBackwardOperator",Structural,"Compiled one-step analytical gradient function using the indexed transformer forward/backward template and loss; a function, not an observed gradient.",ALWAYS,&["ArchitectureSpec","TrainingLayerSupport","LossObjective"]);
    if paired {
        g.edge("GroupAction", "ForwardBackwardOperator");
    }
    g.node(
        "UpdateDirectionRule",
        Exogenous,
        "Native AdamW fixed for the depth and selective training folds.",
        ALWAYS,
    );
    g.mechanism("TrainingTransition",Structural,"The actual step function obtained by composing ForwardBackwardOperator with the optimizer update rule and moment recurrence.",ALWAYS,&["ForwardBackwardOperator","UpdateDirectionRule","LearningRate","AdamBeta1","AdamBeta2","AdamEpsilon","DecayPolicy"]);
    g.mechanism("LearnedState",State,"Deterministic finite fold of TrainingTransition over the INITIAL state and ordered input/target stream (each new state feeds next step). The fold is not a slice with cyclic State_t/State_next arcs.",ALWAYS,&["InitialState","TrainingInputs","TrainingLabels","TrainingTransition","RequestedUpdates"]);
    g.mechanism("FrozenWeights",State,"Trainable parameters retained at the registered training endpoint; evaluation does not change them.",ALWAYS,&["LearnedState"]);
    g.mechanism("ActualWork",Resource,"Completed update count, actual examples and leading matrix/attention MAC accounting, not an adjustment variable for a fixed-exposure depth effect.",ALWAYS,&["TrainingLayerSupport","ArchitectureSpec","BatchSize","RequestedUpdates","TrainingInputs","LearnedState"]);
}
fn eval_layers(g: &mut Graph, max_depth: usize, gate_depth: bool) {
    use Role::*;
    for layer in 1..=max_depth {
        let when = if gate_depth && layer > 2 {
            format!("LayerCount >= {layer}; otherwise typed Inactive (not an observed zero)")
        } else {
            ALWAYS.into()
        };
        let input = format!("EvalLayerInput{layer}");
        let tape = format!("EvalForwardTape{layer}");
        let weights = format!("EvalAttentionProbability{layer}");
        let contraction = format!("EvalAttentionContraction{layer}");
        let output = format!("EvalLayerOutput{layer}");
        let mask = format!("EvaluationMask{layer}");
        g.mechanism(
            &mask,
            Structural,
            "Allowed query/key pairs in the specific block; forbidden scores never contribute.",
            &when,
            &["EvaluationLayerSupport", "LayerCount"],
        );
        if layer == 1 {
            g.mechanism(
                &input,
                State,
                "Actual input embedding/positional representation of the frozen evaluation panel.",
                &when,
                &["EvalPanel", "FrozenWeights", "ArchitectureSpec"],
            );
        } else {
            let prev = format!("EvalLayerOutput{}", layer - 1);
            g.mechanism(&input,State,"Previous active block output enters this block; no signal is manufactured at an inactive block.",&when,&[&prev,"LayerCount"]);
        }
        g.mechanism(&tape,Structural,"Block-local normalization, Q/K/V and other intermediate quantities computed from actual input and frozen tensors.",&when,&[&input,&mask,"FrozenWeights","ArchitectureSpec"]);
        g.mechanism(
            &weights,
            Structural,
            "Head-wise normalized attention scores on allowed support.",
            &when,
            &[&tape, &mask],
        );
        g.mechanism(
            &contraction,
            Structural,
            "Weighted sum of actual projected value vectors.",
            &when,
            &[&tape, &weights],
        );
        g.mechanism(
            &output,
            State,
            "Residual/attention/feedforward block output with shared tokenwise operations.",
            &when,
            &[&input, &contraction, "FrozenWeights", "ArchitectureSpec"],
        );
    }
    let mut p: Vec<String> = (if gate_depth {
        vec![2, max_depth]
    } else {
        vec![max_depth]
    })
    .into_iter()
    .map(|k| format!("EvalLayerOutput{k}"))
    .collect();
    p.push("LayerCount".into());
    g.mechanism(
        "SelectedFinalEvalState",
        State,
        "Select exactly the output of active final block; inactive deeper outputs are not read.",
        ALWAYS,
        &p.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    g.mechanism("Predictions",Measurement,"Frozen scalar/site readout of the selected final hidden state under the registered readout policy.",ALWAYS,&["SelectedFinalEvalState","FrozenWeights","ArchitectureSpec"]);
}
fn prefix() -> Graph {
    use Role::*;
    let mut g = Graph::default();
    architecture(&mut g, true);
    prefix_geometry(&mut g);
    training_fold(&mut g, false);
    g.mechanism("EvalPanel",Exogenous,"Exact complete finite census of the 256 sign-valued eight-token payloads, not 256 independent training units.",ALWAYS,&["InputLaw","SiteGeometry"]);
    g.mechanism(
        "EvalTarget",
        Measurement,
        "Census truth I+O with I=sum(x)/4 and O=(x6-x3)/2.",
        ALWAYS,
        &["EvalPanel", "TargetMap"],
    );
    g.mechanism(
        "BasisFunctions",
        Structural,
        "The invariant I and signed interior O target coordinates evaluated at each census input.",
        ALWAYS,
        &["EvalPanel", "TeacherChart", "SiteGeometry"],
    );
    eval_layers(&mut g, 4, true);
    for (n, m) in [
        (
            "InteriorOrderAmplitude",
            "E[p O]/0.5, signed recovery of the interior contrast.",
        ),
        (
            "InvariantAmplitude",
            "E[p I]/0.5, recovery of the bag-invariant target coordinate.",
        ),
    ] {
        g.mechanism(
            n,
            Measurement,
            m,
            ALWAYS,
            &["Predictions", "BasisFunctions"],
        );
    }
    g.mechanism(
        "SiteLinearCoefficients",
        Measurement,
        "Vector beta_j=E[p*x_j] over the eight independent signs, measuring learned behavior not attention weights.",
        ALWAYS,
        &["Predictions", "EvalPanel"],
    );
    g.mechanism(
        "Mse",
        Measurement,
        "Mean squared error on the complete fixed census.",
        ALWAYS,
        &["Predictions", "EvalTarget"],
    );
    g.mechanism("NonlinearPredictionPower",Measurement,"Power of prediction remaining after the additive sign projection, not a separately trained predictor.",ALWAYS,&["Predictions","SiteLinearCoefficients","EvalPanel"]);
    g.mechanism("MaximumInteriorSwapResponse",Measurement,"Maximum pairing within census across the fixed site 3/6 swap, preserving bag and endpoints.",ALWAYS,&["Predictions","EvalPanel","SiteGeometry"]);
    g.mechanism("CompetenceGuard",Guard,"Original jointly declared thresholds for MSE, invariant and signed-order amplitudes, never used to adjust the treatment effect.",ALWAYS,&["Mse","InvariantAmplitude","InteriorOrderAmplitude"]);
    g.mechanism("SelectiveAddressingGuard",Guard,"Actual sign at site 3 and site 6 peak versus adjacent sites, not a claim about a hidden mechanism.",ALWAYS,&["SiteLinearCoefficients"]);
    g
}
fn cyclic() -> Graph {
    use Role::*;
    let mut g = Graph::default();
    architecture(&mut g, false);
    training_fold(&mut g, true);
    roots(
        &mut g,
        &[
            (
                "CalibrationPanelSeed",
                Exogenous,
                "Fresh Development panel seed used only to estimate retention t.",
            ),
            (
                "EvalPanelSeed",
                Exogenous,
                "Separate protected Discovery assessment panel seed.",
            ),
            (
                "OrbitPartition",
                Exogenous,
                "Registered disjoint Train, Development and Discovery orbit classes.",
            ),
            (
                "FrozenOutputAuditProtocol",
                Exogenous,
                "Full aligned C8 orbit of frozen predictions, all sites/shifts equally weighted.",
            ),
        ],
    );
    g.mechanism("PanelExclusion",Guard,"Scientific obligation: Train, calibration and assessment orbit classes must be disjoint; no selection on measured outcomes.",ALWAYS,&["OrbitPartition","TrainingInputs","CalibrationPanelSeed","EvalPanelSeed"]);
    g.mechanism(
        "CalibrationPanel",
        Exogenous,
        "Calibration orbit census, distinct from assessment data.",
        ALWAYS,
        &["InputLaw", "CalibrationPanelSeed", "OrbitPartition"],
    );
    g.mechanism(
        "CalibrationTarget",
        Measurement,
        "True labels on calibration panel only.",
        ALWAYS,
        &["CalibrationPanel", "TargetMap", "GroupAction"],
    );
    g.mechanism("CalibrationRotationEnsemble",Measurement,"Same frozen evaluation mechanism on calibration panel across all aligned cyclic translations.",ALWAYS,&["FrozenWeights","ArchitectureSpec","EvaluationLayerSupport","CalibrationPanel","GroupAction","FrozenOutputAuditProtocol"]);
    g.mechanism(
        "CalibrationA",
        Measurement,
        "Breaking-output energy on calibration panel.",
        ALWAYS,
        &["CalibrationRotationEnsemble"],
    );
    g.mechanism(
        "CalibrationB",
        Measurement,
        "Inner product of breaking output and breaking true target on calibration panel.",
        ALWAYS,
        &[
            "CalibrationRotationEnsemble",
            "CalibrationTarget",
            "GroupAction",
        ],
    );
    g.mechanism("OutputRetentionPolicy",Structural,"t=clip(B_cal/A_cal,0,1), frozen before evaluation; zero-denominator handled by registered rule.",ALWAYS,&["CalibrationA","CalibrationB"]);
    g.mechanism(
        "EvalPanel",
        Exogenous,
        "Protected assessment orbits independent of calibration values.",
        ALWAYS,
        &["InputLaw", "EvalPanelSeed", "OrbitPartition"],
    );
    g.mechanism(
        "EvalTarget",
        Measurement,
        "True assessment targets on all aligned cyclic views.",
        ALWAYS,
        &["EvalPanel", "TargetMap", "GroupAction"],
    );
    // EvalPanel here denotes the actual full orbit tensor; each layer is vectorized over the orbit.
    g.edge("GroupAction", "EvalPanel");
    g.edge("FrozenOutputAuditProtocol", "EvalPanel");
    eval_layers(&mut g, 2, false);
    g.mechanism(
        "OutputRotationEnsemble",
        Measurement,
        "Aligned C8 response vectors from real, frozen per-view predictions.",
        ALWAYS,
        &[
            "Predictions",
            "EvalPanel",
            "GroupAction",
            "FrozenOutputAuditProtocol",
        ],
    );
    g.mechanism(
        "SymmetryBreakingPower",
        Measurement,
        "A = ||f-P_G f||^2, assessment-panel breaking output energy.",
        ALWAYS,
        &["OutputRotationEnsemble"],
    );
    g.mechanism(
        "SymmetryTargetAlignment",
        Measurement,
        "B = <f-P_G f,y-P_G y>, target-aligned breaking response.",
        ALWAYS,
        &["OutputRotationEnsemble", "EvalTarget", "GroupAction"],
    );
    g.mechanism(
        "SymmetryTargetPower",
        Measurement,
        "P = ||y-P_G y||^2, assessment target-break power (NOT total target power).",
        ALWAYS,
        &["EvalTarget", "GroupAction"],
    );
    g.mechanism(
        "InvariantComponentError",
        Measurement,
        "C = ||P_G f-P_G y||^2, invariant-component error.",
        ALWAYS,
        &["OutputRotationEnsemble", "EvalTarget", "GroupAction"],
    );
    g.mechanism("TargetAlignedGain",Measurement,"alpha = B/P when P>0. At P=0 no such coefficient exists; explicitly degenerate branch, no fabricated ratio.","P > 0",&["SymmetryTargetAlignment","SymmetryTargetPower"]);
    g.mechanism(
        "OrthogonalOutputEnergy",
        Measurement,
        "U=A-B^2/P for P>0; when P=0, U=A and B=0. Separate from minibatch training U_pair.",
        ALWAYS,
        &[
            "SymmetryBreakingPower",
            "SymmetryTargetAlignment",
            "SymmetryTargetPower",
        ],
    );
    g.mechanism(
        "AlignedSquaredError",
        Measurement,
        "P(1-alpha)^2 for P>0; zero aligned-coordinate contribution when P=0.",
        ALWAYS,
        &["SymmetryTargetPower", "TargetAlignedGain"],
    );
    g.mechanism(
        "RawRisk",
        Measurement,
        "R(1)=C+P+A-2B; actual raw frozen output risk.",
        ALWAYS,
        &[
            "InvariantComponentError",
            "SymmetryTargetPower",
            "SymmetryBreakingPower",
            "SymmetryTargetAlignment",
        ],
    );
    g.mechanism(
        "HardProjectionRisk",
        Measurement,
        "R(0)=C+P, hard equivariant output projection risk.",
        ALWAYS,
        &["InvariantComponentError", "SymmetryTargetPower"],
    );
    g.mechanism(
        "CalibratedRisk",
        Measurement,
        "R(t)=C+P+t²A-2tB using calibration-frozen t without assessment leakage.",
        ALWAYS,
        &[
            "InvariantComponentError",
            "SymmetryTargetPower",
            "SymmetryBreakingPower",
            "SymmetryTargetAlignment",
            "OutputRetentionPolicy",
        ],
    );
    g.mechanism(
        "RawMinusProjectedMse",
        Measurement,
        "R(1)-R(0)=A-2B; negative favors retained breaking.",
        ALWAYS,
        &["SymmetryBreakingPower", "SymmetryTargetAlignment"],
    );
    g
}
fn step(paired: bool) -> Graph {
    use Role::*;
    let mut g = Graph::default();
    architecture(&mut g, !paired);
    if !paired {
        prefix_geometry(&mut g);
    }
    roots(
        &mut g,
        &[
            (
                "State_t",
                State,
                "One actual pre-update parameter/moment/cursor state supplied by the fold, not simultaneously the entire trajectory.",
            ),
            (
                "OrderedBatch",
                Exogenous,
                "One actual next ordered base minibatch at this state; stream assignment shared by matched arms.",
            ),
        ],
    );
    if paired {
        roots(
            &mut g,
            &[
                ("GroupAction", Exogenous, "C8 cyclic translations on ring."),
                (
                    "PairedRotationSeed",
                    Exogenous,
                    "Registered nonidentity minibatch rotation stream.",
                ),
                (
                    "SelectivePenaltyLambda",
                    Assigned,
                    "Weight 0/.5 of target-orthogonal output penalty.",
                ),
            ],
        );
        g.mechanism(
            "PairedTrainingRotation",
            Structural,
            "Actual nonidentity cyclic transformation for the current batch.",
            ALWAYS,
            &["OrderedBatch", "GroupAction", "PairedRotationSeed"],
        );
        g.mechanism(
            "TrainingInputs",
            Structural,
            "The two real views in each base pair.",
            ALWAYS,
            &["OrderedBatch", "PairedTrainingRotation", "SiteGeometry"],
        );
        g.mechanism(
            "LossObjective",
            Structural,
            "Two-view supervised objective plus weighted target-informed projected residual.",
            ALWAYS,
            &["SelectivePenaltyLambda"],
        );
    } else {
        g.mechanism(
            "TrainingInputs",
            Structural,
            "Actual current batch input signs.",
            ALWAYS,
            &["OrderedBatch", "SiteGeometry"],
        );
        g.node(
            "LossObjective",
            Exogenous,
            "Registered mean squared loss.",
            ALWAYS,
        );
    }
    g.mechanism(
        "TrainingLabels",
        Structural,
        "Actual teacher targets calculated independently for every presented input view.",
        ALWAYS,
        &["TrainingInputs", "TargetMap"],
    );
    let max_depth = if paired { 2 } else { 4 };
    for layer in 1..=max_depth {
        let when = if layer > 2 {
            format!("LayerCount >= {layer}; otherwise typed Inactive")
        } else {
            ALWAYS.into()
        };
        let input = format!("LayerInput{layer}");
        let tape = format!("ForwardTape{layer}");
        let weights = format!("AttentionProbability{layer}");
        let contraction = format!("AttentionContraction{layer}");
        let output = format!("LayerOutput{layer}");
        let mask = format!("TrainingMask{layer}");
        g.mechanism(
            &mask,
            Structural,
            "Allowed current-layer training query/key pairs.",
            &when,
            &["TrainingLayerSupport", "LayerCount"],
        );
        if layer == 1 {
            g.mechanism(&input,State,"Actual train input embedding and positional terms, with both paired views treated as inputs.",&when,&["TrainingInputs","State_t","ArchitectureSpec"]);
        } else {
            let prev = format!("LayerOutput{}", layer - 1);
            g.mechanism(
                &input,
                State,
                "Previous active block output enters this block.",
                &when,
                &[&prev, "LayerCount"],
            );
        }
        g.mechanism(
            &tape,
            Structural,
            "Current block forward intermediates at the current parameters, including Q/K/V.",
            &when,
            &[&input, &mask, "State_t", "ArchitectureSpec"],
        );
        g.mechanism(
            &weights,
            Structural,
            "Head-wise normalized attention scores on actual training support.",
            &when,
            &[&tape, &mask],
        );
        g.mechanism(
            &contraction,
            Structural,
            "Weighted contraction of projected value vectors.",
            &when,
            &[&tape, &weights],
        );
        g.mechanism(
            &output,
            State,
            "Attention residual and pointwise feedforward output.",
            &when,
            &[&input, &contraction, "State_t", "ArchitectureSpec"],
        );
    }
    let mut p: Vec<String> = (if paired { vec![2] } else { vec![2, 4] })
        .into_iter()
        .map(|k| format!("LayerOutput{k}"))
        .collect();
    p.push("LayerCount".into());
    g.mechanism(
        "SelectedFinalTrainingState",
        State,
        "Actual active last-block output; no reading inactive states.",
        ALWAYS,
        &p.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    g.mechanism(
        "TrainingPrediction",
        Structural,
        "Current outputs from the real forward on presented inputs.",
        ALWAYS,
        &["SelectedFinalTrainingState", "State_t", "ArchitectureSpec"],
    );
    if paired {
        g.mechanism("TrainingPairResidual",Structural,"Aligned pair difference d_f minus fitted minibatch alpha*d_y, with zero-denominator guard. Its Jacobian output direction is target-orthogonal; parameter-space coupling remains unmeasured.",ALWAYS,&["TrainingPrediction","TrainingLabels","PairedTrainingRotation"]);
    }
    g.mechanism(
        "OutputLossGradient",
        Structural,
        "Analytical gradient with respect to the current presented outputs.",
        ALWAYS,
        &["TrainingPrediction", "TrainingLabels", "LossObjective"],
    );
    if paired {
        g.edge("TrainingPairResidual", "OutputLossGradient");
    }
    g.mechanism("FinalHiddenGradient",Structural,"Readout backward derivative with respect to the selected final hidden state; only the active last block receives it directly.",ALWAYS,&["OutputLossGradient","SelectedFinalTrainingState","State_t","ArchitectureSpec"]);
    for layer in (1..=max_depth).rev() {
        let n = format!("BackwardGradient{layer}");
        let tape = format!("ForwardTape{layer}");
        let when = if layer > 2 {
            format!("LayerCount >= {layer}; otherwise typed Inactive")
        } else {
            ALWAYS.into()
        };
        g.mechanism(&n,Structural,"Actual layer-specific analytical backward computation through its forward tape; use final hidden gradient only at the selected last active layer, otherwise next active block gradient.",&when,&[&tape,"LayerCount"]);
        if layer == 2 || layer == 4 {
            g.edge("FinalHiddenGradient", &n);
        }
        if layer < max_depth {
            g.edge(&format!("BackwardGradient{}", layer + 1), &n);
        }
    }
    g.mechanism("ReadoutGradient",Structural,"Gradient of terminal/site readout parameters from current output gradient and actual active final hidden states.",ALWAYS,&["OutputLossGradient","SelectedFinalTrainingState","State_t"]);
    g.mechanism(
        "EmbeddingGradient",
        Structural,
        "Backward gradient of input embedding/positional parameters.",
        ALWAYS,
        &["BackwardGradient1", "TrainingInputs", "State_t"],
    );
    let mut p: Vec<String> = (1..=max_depth)
        .map(|k| format!("BackwardGradient{k}"))
        .collect();
    p.extend(["ReadoutGradient".into(), "EmbeddingGradient".into()]);
    g.mechanism(
        "ParameterGradient",
        Structural,
        "Aggregate native analytical gradient over real presented views and active tensors.",
        ALWAYS,
        &p.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    // Same update mechanism as the Q4 unroll, with ordinary AdamW fixed for training folds.
    let _ = update(
        &mut g,
        "State_t",
        "ParameterGradient",
        "State_next",
        "",
        false,
    );
    g
}
fn update(
    g: &mut Graph,
    source: &str,
    gradient: &str,
    target: &str,
    suffix: &str,
    rule_action: bool,
) -> Vec<String> {
    use Role::*;
    if !g.nodes.contains_key("UpdateDirectionRule") {
        g.node(
            "UpdateDirectionRule",
            if rule_action { Assigned } else { Exogenous },
            "Native AdamW or own-state per-tensor norm-matched first moment; Q3/Q12 native fixed.",
            ALWAYS,
        );
    }
    let m = format!("UpdatedOptimizerMoments{suffix}");
    let shadow = format!("NativeAdaptiveVector{suffix}");
    let norm = format!("AdaptiveUpdateNorm{suffix}");
    let applied = format!("AppliedAdaptiveUpdate{suffix}");
    g.mechanism(&m,State,"First and second moments and optimizer clock updated from this branch's own previous state and actual gradient.",ALWAYS,&[source,gradient,"AdamBeta1","AdamBeta2"]);
    g.mechanism(&shadow,Structural,"Native adaptive step vector computed from own new bias-corrected moments and registered epsilon/LR, excluding decoupled decay.",ALWAYS,&[&m,"AdamEpsilon","LearningRate"]);
    g.mechanism(&norm,Structural,"L2 norm of own native adaptive vector per named tensor, used as the alternate rule's shadow reference (not another arm's later norm).",ALWAYS,&[&shadow,"ArchitectureSpec"]);
    g.mechanism(&applied,Structural,"Native direction, or bias-corrected first moment rescaled to own native per-tensor norm, scalar/zero shams preserved.",ALWAYS,&["UpdateDirectionRule",&m,&shadow,&norm]);
    g.mechanism(target,State,"Updated parameters after the chosen adaptive displacement and decoupled decay, rounded in native arithmetic, with branch-local new moments and incremented data cursor.",ALWAYS,&[source,&m,&applied,"DecayPolicy","LearningRate"]);
    vec![m, shadow, norm, applied]
}
fn trajectory() -> Graph {
    use Role::*;
    let mut g = Graph::default();
    architecture(&mut g, false);
    roots(
        &mut g,
        &[
            (
                "FrozenCheckpointClock",
                Exogenous,
                "Exact historical source clock 32, not a causal intervention on past history.",
            ),
            (
                "FrozenWeights",
                State,
                "Authenticated Model11 LL2 source parameters at clock 32.",
            ),
            (
                "StoredOptimizerMoments",
                State,
                "Authenticated Model11 LL2 source optimizer moments and native training clock.",
            ),
            (
                "TrainingPoolSeed",
                Exogenous,
                "Original source training stream generator identity.",
            ),
            (
                "CheckpointCursor",
                State,
                "Preserved source data cursor defining the next ordered minibatches.",
            ),
            (
                "EvalPanelSeed",
                Exogenous,
                "Fresh shared Development panel seed for both hypothetical rule values and clocks.",
            ),
            (
                "OrbitPartition",
                Exogenous,
                "Development exclusions and original source-unit identity.",
            ),
            (
                "TrajectoryHorizon",
                Exogenous,
                "Fixed eight actual ordered updates from clock 32 to 40.",
            ),
        ],
    );
    g.mechanism("State_32",State,"Exact same source potential state for either rule; no assignment can rewrite its parameters, moments or cursor.",ALWAYS,&["FrozenWeights","StoredOptimizerMoments","CheckpointCursor","FrozenCheckpointClock"]);
    g.mechanism("OrderedBatchStream",Exogenous,"Eight ordered next-batch payloads fixed from the original native cursor, stream, law and batch size.",ALWAYS,&["TrainingPoolSeed","CheckpointCursor","InputLaw","BatchSize","TrajectoryHorizon"]);
    g.node(
        "LossObjective",
        Exogenous,
        "Original native supervised squared-error objective.",
        ALWAYS,
    );
    g.mechanism("ForwardBackwardOperator",Structural,"The same compiled one-step gradient function specialized to historical local support and architecture; optimizer rule follows explicitly below.",ALWAYS,&["ArchitectureSpec","TrainingLayerSupport","LossObjective"]);
    g.mechanism(
        "FrozenEvaluationOperator",
        Structural,
        "Exact local LL2 forward/readout operator under fixed eval masks and architecture.",
        ALWAYS,
        &["ArchitectureSpec", "EvaluationLayerSupport"],
    );
    g.mechanism("EvalPanel",Exogenous,"One fresh 512-orbit Development panel per original block, shared across teachers and rule values/clocks.",ALWAYS,&["InputLaw","EvalPanelSeed","OrbitPartition"]);
    g.mechanism(
        "EvalTarget",
        Measurement,
        "Actual target labels at the common fresh panel.",
        ALWAYS,
        &["EvalPanel", "TargetMap"],
    );
    g.mechanism(
        "BasisFunctions",
        Structural,
        "Registered along/off teacher template basis evaluated at the same panel.",
        ALWAYS,
        &["EvalPanel", "SiteGeometry"],
    );
    g.mechanism(
        "Gram",
        Measurement,
        "Actual panel Gram matrix of basis functions used by the independent scorer.",
        ALWAYS,
        &["BasisFunctions"],
    );
    g.mechanism(
        "GramGate",
        Guard,
        "Registered finite-panel Gram validity gate; coefficient readouts are only defined under its supported condition.",
        ALWAYS,
        &["Gram"],
    );
    for clock in 33..=40 {
        let state = format!("State_{}", clock - 1);
        let batch = format!("OrderedBatch_{clock}");
        let gradient = format!("ParameterGradient_{clock}");
        let next = format!("State_{clock}");
        g.mechanism(&batch,Structural,"The actual next common ordered native minibatch at this step, independent of rule value.",ALWAYS,&["OrderedBatchStream"]);
        g.mechanism(&gradient,Structural,"Actual analytical gradient from own branch state, next common batch, original teacher and fixed forward/backward mechanism.",ALWAYS,&[&state,&batch,"TargetMap","ForwardBackwardOperator"]);
        update(&mut g, &state, &gradient, &next, &format!("_{clock}"), true);
    }
    for clock in [32, 33, 40] {
        let state = format!("State_{clock}");
        let pred = format!("Predictions_{clock}");
        g.mechanism(&pred,Measurement,"Frozen forward at this actual clock's parameter state, using identical fixed readout panel and local support.",ALWAYS,&[&state,"FrozenEvaluationOperator","EvalPanel"]);
        for (m, desc) in [
            (
                "AlongCoeff",
                "Signed along-template coefficient from common Gram/target basis.",
            ),
            (
                "OffCoeff",
                "Signed off-template coefficient from common Gram/target basis.",
            ),
            ("Mse", "Mean squared error on actual common panel."),
        ] {
            let n = format!("{m}_{clock}");
            let parents: Vec<&str> = if m == "Mse" {
                vec![&pred, "EvalTarget"]
            } else {
                vec![&pred, "BasisFunctions", "Gram"]
            };
            g.mechanism(&n, Measurement, desc, ALWAYS, &parents);
        }
    }
    g.mechanism("SourceStateGuard",Guard,"Source tensor/clock/cursor identity and eligibility checked before intervention; not a physical cause of actual historical state.",ALWAYS,&["State_32","FrozenCheckpointClock"]);
    g.mechanism("TrajectoryStreamGuard",Guard,"Chronological common minibatch identity and no panel reuse; neither an extra unit nor a treatment adjustment.",ALWAYS,&["OrderedBatchStream","EvalPanel","OrbitPartition"]);
    let n: Vec<String> = (33..=40)
        .map(|c| format!("AdaptiveUpdateNorm_{c}"))
        .chain((33..=40).map(|c| format!("AppliedAdaptiveUpdate_{c}")))
        .collect();
    g.mechanism("TrajectoryNormGuard",Guard,"Verify per-tensor own-shadow matching, scalar/zero cases and actual rounded displacement. Pair-specific constraints verified against native captures.",ALWAYS,&n.iter().map(String::as_str).collect::<Vec<_>>());
    g.mechanism("ActualWork",Resource,"Per-rule realized training/evaluation work at the registered horizon; the external paired protocol accounts for one shared gradient, branch-specific later gradients and own-shadow writes separately.",ALWAYS,&["TrajectoryHorizon","TrainingLayerSupport","ArchitectureSpec","BatchSize","State_40","EvalPanel"]);
    g
}
struct Query<'a> {
    name: &'a str,
    outcomes: &'a [&'a str],
    actions: &'a [&'a str],
    guards: &'a [&'a str],
    resources: &'a [&'a str],
    regime: &'a str,
}
fn scope(g: &Graph, q: &Query) -> String {
    let mut s = format!(
        "revision common-scm-candidate-v1\ncontext {} structural candidate; evidence restricted to actual measured study\nregime {}\nguards {}\nresources {}\nvalidation -\n",
        q.name,
        q.regime,
        join(q.guards),
        join(q.resources)
    );
    for (n, id) in &g.nodes {
        let a = if q.actions.contains(&n.as_str()) {
            assert_eq!(id.role, Role::Assigned);
            "admitted"
        } else if id.role == Role::Exogenous {
            "fixed"
        } else {
            "forbidden"
        };
        let o = if q.outcomes.contains(&n.as_str())
            || q.guards.contains(&n.as_str())
            || q.resources.contains(&n.as_str())
        {
            "measurement"
        } else {
            "unmeasured"
        };
        s.push_str(&format!("support {n} {a} {o}\n"));
    }
    s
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
/// Explicit identity families: a layer or a clock index instantiates the same
/// structural variable, rather than inventing a separate mechanism per branch.
fn canonical_family(identity: &str) -> (String, String) {
    let layer_families = [
        "TrainingLayerSupport",
        "EvaluationLayerSupport",
        "TrainingMask",
        "EvaluationMask",
        "LayerInput",
        "LayerOutput",
        "ForwardTape",
        "AttentionProbability",
        "AttentionContraction",
        "BackwardGradient",
        "EvalLayerInput",
        "EvalLayerOutput",
        "EvalForwardTape",
        "EvalAttentionProbability",
        "EvalAttentionContraction",
    ];
    for family in layer_families {
        if let Some(index) = identity
            .strip_prefix(family)
            .and_then(|suffix| suffix.parse::<usize>().ok())
        {
            return (format!("{family}[layer]"), format!("layer {index}"));
        }
    }
    if ["TrainingLayerSupport", "EvaluationLayerSupport"].contains(&identity) {
        return (
            format!("{identity}[layer]"),
            "all active layers (array)".into(),
        );
    }
    let clocks = [
        "State",
        "OrderedBatch",
        "ParameterGradient",
        "UpdatedOptimizerMoments",
        "NativeAdaptiveVector",
        "AdaptiveUpdateNorm",
        "AppliedAdaptiveUpdate",
        "Predictions",
        "AlongCoeff",
        "OffCoeff",
        "Mse",
    ];
    if let Some((family, index)) = identity.rsplit_once('_') {
        if clocks.contains(&family) && index.parse::<usize>().is_ok() {
            return (format!("{family}[clock]"), format!("clock {index}"));
        }
    }
    if let Some(index_role) = match identity {
        "State_t" => Some("current clock (step input)"),
        "State_next" => Some("next clock (step output)"),
        "InitialState" => Some("initial fold state"),
        "LearnedState" => Some("terminal fold state"),
        _ => None,
    } {
        return ("State[clock]".into(), index_role.into());
    }
    if clocks.contains(&identity) {
        return (
            format!("{identity}[clock]"),
            "step-local or registered frozen endpoint".into(),
        );
    }
    (identity.into(), "unindexed".into())
}
fn edge_parent(g: &Graph, from: &str, to: &str) {
    assert!(
        g.arrows.contains(&(from.into(), to.into())),
        "required {from}->{to}"
    );
}
fn independent(g: &Graph, from: &str, to: &str) {
    assert!(
        !g.ancestors(&[to]).contains(from),
        "unexpected directed leakage {from}->{to}"
    );
}
fn query_compiler(g: &Graph, q: &Query, path: &Path, cli: &Path) {
    assert!(
        g.nodes.len() <= 128,
        "{} above compiler graph profile limit: {}",
        q.name,
        g.nodes.len()
    );
    let n = q.name;
    write(path, &format!("{n}.scope"), &scope(g, q));
    let out = path.join(format!("{n}.compiled"));
    assert!(!out.exists(), "never overwrite a compiled receipt");
    let output = std::process::Command::new(cli)
        .arg("graph-compile")
        .arg(path.join(format!("{n}.admg")))
        .arg(join(q.outcomes))
        .arg(join(q.actions))
        .arg("-")
        .arg(path.join(format!("{n}.scope")))
        .arg(&out)
        .output()
        .unwrap();
    write(
        path,
        &format!("{n}.compile.log"),
        &String::from_utf8_lossy(&output.stdout),
    );
    assert!(
        output.status.success(),
        "{} compiler failed: {}",
        n,
        String::from_utf8_lossy(&output.stderr)
    );
}
// Finite closure certificate generated from exactly emitted graph. Lean independently checks
// all edges obey order, no edges leave asserted reachable closure, and outcome outside closure.
fn lean_cert(graphs: &[(&str, &Graph, &[(&str, &str)])]) -> String {
    let mut s = String::from(
        "import Lean\n\n-- All the edges below are indexed from the emitted candidate context graphs.\n-- Closure certificates are finite graph claims only, not proofs of learned numerical effects.\ndef respects (edges : List (Nat × Nat)) : Bool := edges.all (fun e => e.1 < e.2)\ndef closed (edges : List (Nat × Nat)) (reached : List Nat) : Bool :=\n  edges.all (fun e => !(reached.contains e.1) || reached.contains e.2)\n\n-- General theorem: a closed set containing a source contains every reachable vertex.\ninductive DirectedPath (edges : List (Nat × Nat)) : Nat → Nat → Prop where\n  | refl (a : Nat) : DirectedPath edges a a\n  | step {a b c : Nat} : DirectedPath edges a b → (b,c) ∈ edges → DirectedPath edges a c\n\ntheorem closed_sound (edges : List (Nat × Nat)) (reached : List Nat)\n    (h : closed edges reached = true) :\n    ∀ x y, (x,y) ∈ edges → x ∈ reached → y ∈ reached := by\n  unfold closed at h\n  intro x y hedge hx\n  have he := List.all_eq_true.mp h (x,y) hedge\n  simp at he\n  exact he.resolve_left (fun hnot => hnot hx)\n\ntheorem closed_contains (edges : List (Nat × Nat)) (reached : List Nat) (a b : Nat)\n    (ha : a ∈ reached)\n    (hclosed : ∀ x y, (x,y) ∈ edges → x ∈ reached → y ∈ reached)\n    (hp : DirectedPath edges a b) : b ∈ reached := by\n  induction hp with\n  | refl => exact ha\n  | step _ hedge ih => exact hclosed _ _ hedge ih\n\ntheorem closed_no_path (edges : List (Nat × Nat)) (reached : List Nat) (a b : Nat)\n    (ha : a ∈ reached) (hb : b ∉ reached)\n    (hclosed : ∀ x y, (x,y) ∈ edges → x ∈ reached → y ∈ reached) :\n    ¬ DirectedPath edges a b := by\n  intro hp\n  exact hb (closed_contains edges reached a b ha hclosed hp)\n\n",
    );
    for (name, g, checks) in graphs {
        let order = g.order();
        let ix: BTreeMap<&str, usize> = order
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let ident = name.replace('-', "_");
        s.push_str(&format!("-- Topological order: {}\ndef {ident}_edges : List (Nat × Nat) := [{}]\ntheorem {ident}_acyclic_order : respects {ident}_edges = true := by native_decide\n",order.join(", "),g.arrows.iter().map(|(a,b)|format!("({}, {})",ix[a.as_str()],ix[b.as_str()])).collect::<Vec<_>>().join(",")));
        for (i, (a, b)) in checks.iter().enumerate() {
            let mut closure = BTreeSet::from([a.to_string()]);
            loop {
                let old = closure.len();
                for (p, q) in &g.arrows {
                    if closure.contains(p) {
                        closure.insert(q.clone());
                    }
                }
                if old == closure.len() {
                    break;
                }
            }
            assert!(!closure.contains(*b));
            s.push_str(&format!("-- No directed path from {a} to {b}.\ndef {ident}_reachable_{i} : List Nat := [{}]\ntheorem {ident}_closed_{i} : closed {ident}_edges {ident}_reachable_{i} = true := by native_decide\ntheorem {ident}_excludes_{i} : ({ident}_reachable_{i}.contains {} && !{ident}_reachable_{i}.contains {}) = true := by native_decide\ntheorem {ident}_no_path_{i} : ¬ DirectedPath {ident}_edges {} {} := by\n  apply closed_no_path {ident}_edges {ident}_reachable_{i}\n  · native_decide\n  · native_decide\n  · exact closed_sound {ident}_edges {ident}_reachable_{i} {ident}_closed_{i}\n",closure.iter().map(|n|ix[n.as_str()].to_string()).collect::<Vec<_>>().join(","),ix[a],ix[b],ix[a],ix[b]));
        }
    }
    s
}
fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(
        args.len(),
        4,
        "usage: common MODEL11.admg EXISTING_CAUSAL_CLI NEW_OUTPUT_DIR"
    );
    let source = fs::read_to_string(&args[1]).unwrap();
    let cli = PathBuf::from(&args[2]);
    let path = PathBuf::from(&args[3]);
    fs::create_dir(&path).unwrap();
    let legacy = Graph::parse_legacy(&source);
    assert_eq!((legacy.nodes.len(), legacy.arrows.len()), (181, 427));
    let canonical_legacy = legacy.rename("RingGeometry", "SiteGeometry");
    let reconstructed = canonical_legacy.rename("SiteGeometry", "RingGeometry");
    assert_eq!(legacy.admg(), reconstructed.admg());
    write(&path, "model11-exact.admg", &source);
    write(
        &path,
        "model11-canonical-identities.admg",
        &canonical_legacy.admg(),
    );
    let a = prefix();
    let b = cyclic();
    let c = trajectory();
    let sa = step(false);
    let sb = step(true);
    independent(&b, "EvalTarget", "OutputRetentionPolicy");
    independent(&b, "EvalPanel", "CalibrationRotationEnsemble");
    independent(&b, "SelectivePenaltyLambda", "TrainingInputs");
    edge_parent(&sb, "PairedTrainingRotation", "TrainingInputs");
    edge_parent(&sb, "TrainingInputs", "TrainingLabels");
    edge_parent(&sb, "TrainingPairResidual", "OutputLossGradient");
    edge_parent(&sa, "LayerCount", "SelectedFinalTrainingState");
    independent(&c, "UpdateDirectionRule", "State_32");
    independent(&c, "UpdateDirectionRule", "OrderedBatchStream");
    independent(&c, "State_40", "State_33");
    edge_parent(&c, "State_39", "ParameterGradient_40");
    edge_parent(&c, "ParameterGradient_40", "UpdatedOptimizerMoments_40");
    edge_parent(&c, "NativeAdaptiveVector_40", "AdaptiveUpdateNorm_40");
    edge_parent(&c, "AdaptiveUpdateNorm_40", "AppliedAdaptiveUpdate_40");
    assert!(
        a.ancestors(&["InteriorOrderAmplitude"])
            .contains("LayerCount")
    );
    assert!(
        b.ancestors(&["OrthogonalOutputEnergy"])
            .contains("SelectivePenaltyLambda")
    );
    assert!(
        c.ancestors(&["OffCoeff_40"])
            .contains("UpdateDirectionRule")
    );
    let queries = [
        Query {
            name: "q3-depth",
            outcomes: &["InteriorOrderAmplitude"],
            actions: &["LayerCount"],
            guards: &["CompetenceGuard", "SelectiveAddressingGuard"],
            resources: &["ActualWork", "ActiveParameterCount"],
            regime: "assigned",
        },
        Query {
            name: "q12-selective",
            outcomes: &["OrthogonalOutputEnergy"],
            actions: &["SelectivePenaltyLambda"],
            guards: &[
                "SymmetryTargetAlignment",
                "InvariantComponentError",
                "CalibratedRisk",
                "PanelExclusion",
            ],
            resources: &["ActualWork"],
            regime: "assigned",
        },
        Query {
            name: "q4-trajectory",
            outcomes: &["OffCoeff_40"],
            actions: &["UpdateDirectionRule"],
            guards: &[
                "SourceStateGuard",
                "TrajectoryNormGuard",
                "TrajectoryStreamGuard",
                "GramGate",
                "OffCoeff_33",
                "Mse_40",
                "AlongCoeff_40",
            ],
            resources: &["ActualWork"],
            regime: "source-fork",
        },
    ];
    let graphs = [
        ("legacy11", &canonical_legacy),
        ("q3-depth", &a),
        ("q12-selective", &b),
        ("q4-trajectory", &c),
        ("q3-step-template", &sa),
        ("q12-step-template", &sb),
    ];
    let mut node_rows = String::from("context\tvertex\trole\tactivation\tphysical_meaning\n");
    let mut edge_rows = String::from("context\tfrom\tto\trelationship_type\tchild_mechanism\n");
    let mut stats = String::from("context\tvertices\tarrows\n");
    let mut shared = BTreeMap::<String, BTreeSet<&str>>::new();
    for (name, g) in graphs {
        g.order();
        stats.push_str(&format!("{name}\t{}\t{}\n", g.nodes.len(), g.arrows.len()));
        if name != "legacy11" {
            write(&path, &format!("{name}.admg"), &g.admg());
        }
        for (n, d) in &g.nodes {
            shared.entry(n.clone()).or_default().insert(name);
            node_rows.push_str(&format!(
                "{name}\t{n}\t{}\t{}\t{}\n",
                d.role.tag(),
                d.activation,
                d.meaning
            ));
        }
        for (p, ch) in &g.arrows {
            edge_rows.push_str(&format!(
                "{name}\t{p}\t{ch}\t{}\t{}\n",
                match g.nodes[ch].role {
                    Role::Guard => "validation dependency (not causal adjustment)",
                    Role::Resource => "resource accounting dependency",
                    Role::Measurement => "deterministic measurement dependency",
                    _ if name == "legacy11" => "historically asserted structural dependency",
                    _ => "asserted functional parent (not an estimated coefficient)",
                },
                g.nodes[ch].meaning
            ));
        }
    }
    let mut sharing = String::from("canonical_identity\tactive_contexts\n");
    let mut family_rows =
        String::from("concrete_identity\tcanonical_family\tindex_role\tactive_contexts\n");
    let mut families = BTreeSet::new();
    for (id, ctx) in &shared {
        let context_names = ctx.iter().copied().collect::<Vec<_>>().join(",");
        sharing.push_str(&format!("{id}\t{}\n", context_names));
        let (family, role) = canonical_family(id);
        family_rows.push_str(&format!("{id}\t{family}\t{role}\t{context_names}\n"));
        families.insert(family);
    }
    stats.push_str(&format!("canonical registry (distinct concrete names; indexed families reconciled separately)\t{}\tcontext-specific\n",shared.len()));
    stats.push_str(&format!("canonical variable families (including historical and diagnostic families)\t{}\tnot a flat graph\n", families.len()));
    write(&path, "node-registry.tsv", &node_rows);
    write(&path, "edge-registry.tsv", &edge_rows);
    write(&path, "shared-identities.tsv", &sharing);
    write(&path, "identity-families.tsv", &family_rows);
    write(&path, "counts.tsv", &stats);
    let leans = [
        ("q3-depth", &a, &[][..]),
        (
            "q12-selective",
            &b,
            &[
                ("EvalPanel", "OutputRetentionPolicy"),
                ("EvalTarget", "OutputRetentionPolicy"),
                ("SelectivePenaltyLambda", "TrainingInputs"),
            ][..],
        ),
        (
            "q4-trajectory",
            &c,
            &[
                ("UpdateDirectionRule", "State_32"),
                ("UpdateDirectionRule", "OrderedBatchStream"),
                ("State_40", "State_33"),
            ][..],
        ),
    ];
    write(&path, "GraphObligations.lean", &lean_cert(&leans));
    for (g, q) in [&a, &b, &c].into_iter().zip(&queries) {
        query_compiler(g, q, &path, &cli);
    }
    println!(
        "{stats}PASS: aliases, native legacy graph set identity, context DAGs, required causal paths, no leakage, no backward time path, actual query-scope compilation."
    );
}
