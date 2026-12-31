//! Q4 normalization context extension. Uses the same Graph/Query, identity
//! registry and compiler as the unchanged Q3/Q12 amendment, with a separate
//! context projection and source/receipt manifest. No acquisition operations.
use super::*;

fn unlink(graph: &mut Graph, parent: &str, child: &str) {
    assert!(
        graph.arrows.remove(&(parent.into(), child.into())),
        "missing inherited {parent}->{child}"
    );
}

/// Specialize the cyclic ordinary training context: the three native
/// normalization rules have identical named affine tensors and shape. Policy
/// changes the actual row function and gradient, not the initialization map.
fn normalization_rules(graph: &mut Graph) {
    graph.adjust("NormPolicy", "assigned", "A centered numerator and centered-variance denominator; B centered numerator and uncentered second-moment denominator; C retains the channel mean in numerator at that same denominator FUNCTION. All five shared sites, same γ,β and epsilon. B/C may realize different scalars as states evolve.");
    graph.adjust("TeacherChart", "assigned", "Assigned original O or novel N mixture of the same two finite target-basis functions. Labels change; common named parameters, ordered input sequence and evaluation panel do not.");
    graph.adjust(
        "LayerCount",
        "exogenous",
        "Two fixed active blocks in every normalization arm.",
    );
    graph.adjust("ArchitectureSpec", "mechanism", "Fixed n=8 width32 heads4 FFN64 two-block circular LL2-compatible shapes, shared positional row and signed relative bias parameterization; normalization row FUNCTION represented separately and does not change named tensor shapes/values.");
    unlink(graph, "NormPolicy", "ArchitectureSpec");
    graph.add("ChannelMeanProjection","mechanism",ACTIVE,"A/B remove the all-ones feature-channel direction x−μ1, C retains x. This is a per-token channel operation, not a spatial projection.",&["NormPolicy"]);
    graph.add("NormalizerDenominatorRule","mechanism",ACTIVE,"A scales by sqrt(centered variance+ε); B/C scale by sqrt(E[x²]+ε), same function of each own row, not same realized scalar across evolved models. ε=10⁻⁵.",&["NormPolicy"]);
    graph.adjust("GroupAction","exogenous","Fixed cyclic translations C8 on the sequence; not a data augmentation operation in this normalization study.");
    graph.add("SharedSpatialEquivarianceLaw","mechanism",ACTIVE,"Shared pointwise row maps commute with site reindexing. Under registered circular support, tied bias and shared position rows all three normalizers preserve the same C8 symmetry. This is a structural law, not an outcome improvement or an assessed extra mediator.",&["GroupAction","SiteGeometry","TrainingLayerSupport","EvaluationLayerSupport","ArchitectureRelation","PositionalTying","ChannelMeanProjection","NormalizerDenominatorRule"]);
}

fn unpair(graph: &mut Graph) {
    for node in [
        "PairedRotationSeed",
        "PairedTrainingRotation",
        "SelectivePenaltyLambda",
    ] {
        graph.remove(node);
    }
    graph.adjust("TrainingInputs","mechanism","Actual ordinary ordered training input draws, without paired rotational views, matched across all six O/N × A/B/C arms within a seed block.");
    graph.adjust("TrainingLabels","mechanism","Actual original or novel teacher labels applied to each given ordinary input; same geometric basis and input stream.");
    graph.adjust("LossObjective","exogenous","Fixed ordinary mean squared supervised loss; no selective paired penalty in this normalization study.");
}

fn fold(mut graph: Graph) -> Graph {
    unpair(&mut graph);
    for node in [
        "FrozenOutputAuditProtocol",
        "CalibrationPanelSeed",
        "CalibrationPanel",
        "CalibrationTarget",
        "CalibrationRotationEnsemble",
        "CalibrationA",
        "CalibrationB",
        "OutputRetentionPolicy",
        "OutputRotationEnsemble",
        "SymmetryBreakingPower",
        "SymmetryTargetAlignment",
        "SymmetryTargetPower",
        "InvariantComponentError",
        "TargetAlignedGain",
        "OrthogonalOutputEnergy",
        "AlignedSquaredError",
        "RawRisk",
        "HardProjectionRisk",
        "CalibratedRisk",
        "RawMinusProjectedMse",
    ] {
        graph.remove(node);
    }
    for child in ["ForwardBackwardOperator", "EvalPanel", "EvalTarget"] {
        unlink(&mut graph, "GroupAction", child);
    }
    normalization_rules(&mut graph);
    graph.edge("ChannelMeanProjection", "ForwardBackwardOperator");
    graph.edge("NormalizerDenominatorRule", "ForwardBackwardOperator");
    graph.adjust("ForwardBackwardOperator","mechanism","Analytical transformer step with the shared two-block architecture, actual fixed LL2 masks, ordinary square loss, and selected channel numerator/denominator at each of five sites. Native handwritten backward depends on both policies; B differentiates second-moment denominator with direction x/s, not centered z.");
    graph.adjust("ActualWork","resource","Per actual arm 32 completed updates ×32 unique Train inputs, 140247040 leading forward and 280494080 backward MACs, two actual 512-example panel forwards without extra energy measurement pass; same counts across all matched policies.");
    graph.adjust("EvalPanel","exogenous","One fresh common 512-example Development panel per matched block. All six panels mutually disjoint and exclude earlier/reserved same-domain orbits; same panel both clocks and all six arms, no repeated C8 full-orbit averaging.");
    graph.adjust("EvalTarget","measurement","Actual O or N teacher target on common panel, same H basis with assigned coefficient vector a.");
    graph.adjust("PanelExclusion","guard","Verify actual Train/Development disjoint classes and exclusion of all preceding/reserved Development orbits with six newly disjoint panels. Not an outcome adjustment.");
    graph.adjust("FrozenWeights","state","Actual trained weights at clock32. Initial weights at clock0 are accessed from InitialState separately; frozen forwards do not retrain either checkpoint.");
    // Detailed terminal-clock forward reuses the actual layer tapes, adding a
    // distinct final-readout normalization tape (fifth site) rather than pretending
    // the pre-attention site and final-readout site are the same metric.
    for layer in 1..=2 {
        let tape = format!("EvalForwardTape{layer}");
        graph.edge("ChannelMeanProjection", &tape);
        graph.edge("NormalizerDenominatorRule", &tape);
        graph.adjust(&tape,"mechanism","Actual block forward tape contains its pre-attention and pre-FFN row inputs, normalization statistics, normalized outputs, attention and residual/feedforward operations at the selected numerator/denominator policies.");
    }
    graph.add("EvalFinalNormalizationTape","mechanism",ACTIVE,"Fifth actual shared normalization site at final selected hidden row, including raw channel mean/variance energy and normalized pre-readout output (same γ,β tensor shape).",&["SelectedFinalEvalState","FrozenWeights","ChannelMeanProjection","NormalizerDenominatorRule","ArchitectureSpec"]);
    unlink(&mut graph, "SelectedFinalEvalState", "Predictions");
    graph.edge("EvalFinalNormalizationTape", "Predictions");
    graph.adjust("Predictions","measurement","Actual clock32 panel outputs from normalized final hidden state and trained readout; no projection or shrinkage.");
    graph.add("FrozenEvaluationOperator","mechanism",ACTIVE,"Same declared two-block native forward/readout including all five selected row functions; the immutable state and chosen panel are supplied as arguments.",&["ArchitectureSpec","EvaluationLayerSupport","ChannelMeanProjection","NormalizerDenominatorRule"]);
    graph.add("InitialEvaluationTape","mechanism",ACTIVE,"One actual clock0 forward from InitialState under the assigned norm on the common panel, returning output, all attention and all five raw input-channel energy observations; no influence from trained weights.",&["InitialState","FrozenEvaluationOperator","EvalPanel"]);
    graph.add("Predictions_0","measurement",ACTIVE,"Clock0 actual panel predictions from the same initial evaluation tape, not a zero or imputed baseline.",&["InitialEvaluationTape"]);
    graph.add("BasisFunctions","mechanism",ACTIVE,"The two actual independent finite reference template functions H evaluated on panel inputs; fixed geometry, same basis for O/N.",&["EvalPanel","SiteGeometry"]);
    graph.add("TargetChartCoefficients","mechanism",ACTIVE,"Registered assigned coefficient vector a for O or N in the common basis, not fitted model coefficients.",&["TeacherChart"]);
    graph.add("Gram","measurement",ACTIVE,"Finite evaluation Gram matrix G of actual two basis functions, same for all arms within each block.",&["BasisFunctions"]);
    graph.add("GramGate","guard",ACTIVE,"Actual Gram-validity gate with eigenvalues [.5,1.5]; fitted coefficients defined only when this holds.",&["Gram"]);
    for clock in [0, 32] {
        let prediction = if clock == 0 {
            "Predictions_0"
        } else {
            "Predictions"
        };
        let raw = format!("RawInner_{clock}");
        graph.add(
            &raw,
            "measurement",
            ACTIVE,
            "Actual inner-product vector <H,f> on common panel, prior to finite Gram correction.",
            &[prediction, "BasisFunctions"],
        );
        let along = format!("AlongCoeff_{clock}");
        let off = format!("OffCoeff_{clock}");
        let perpendicular = format!("NormalizationTargetPerpendicular_{clock}");
        let mse = format!("Mse_{clock}");
        let projection = format!("TemplateError_{clock}");
        let residual = format!("TemplateResidual_{clock}");
        graph.add(
            &along,
            "measurement",
            ACTIVE,
            "Signed along coefficient of G⁻¹<H,f>, with valid finite Gram.",
            &[&raw, "Gram"],
        );
        graph.add(&off,"measurement",ACTIVE,"Signed off (reverse-neighbor) coefficient of G⁻¹<H,f>, not an attention-map measurement.",&[&raw,"Gram"]);
        graph.add(
            &perpendicular,
            "measurement",
            ACTIVE,
            "Target-perpendicular fitted direction a[0]*β_off−a[1]*β_along; signed.",
            &[&along, &off, "TargetChartCoefficients"],
        );
        graph.add(
            &mse,
            "measurement",
            ACTIVE,
            "Raw prediction MSE directly versus actual target; no selected shrinkage.",
            &[prediction, "EvalTarget"],
        );
        graph.add(
            &projection,
            "measurement",
            ACTIVE,
            "In-template squared error (β−a)^T G (β−a), separate from orthogonal residual.",
            &[&along, &off, "Gram", "TargetChartCoefficients"],
        );
        graph.add(&residual,"measurement",ACTIVE,"Out-of-template prediction energy E[(f−Hβ)²], without assuming it is independent of or a mediator of other errors.",&[prediction,"BasisFunctions",&along,&off]);
        let energy = format!("NormalizationChannelEnergy_{clock}");
        if clock == 0 {
            graph.add(&energy,"measurement",ACTIVE,"Five-site actual mean-energy and total-energy vector from raw input rows at clock0, computed in same forward tape: E[μ²] and E[μ²+variance] before applying row normalization/affine.",&["InitialEvaluationTape"]);
        } else {
            graph.add(&energy,"measurement",ACTIVE,"Five-site actual mean-energy and total-energy vector at clock32 from raw inputs to pre-attention/pre-FFN/final-readout norms, measured in same forward (not output of normalization).",&["EvalForwardTape1","EvalForwardTape2","EvalFinalNormalizationTape"]);
        }
        graph.add(&format!("NormalizationFirstSiteMeanEnergyFraction_{clock}"),"measurement",ACTIVE,"Distinct site0 (first pre-attention normalization input) mean-channel energy divided by total row energy at this clock; actual ratio of measured sums.",&[&energy]);
        graph.add(&format!("NormalizationFinalSiteMeanEnergyFraction_{clock}"),"measurement",ACTIVE,"Distinct site4 (final-readout normalization input) mean-channel energy divided by total row energy at this clock. Not the first-site scalar, standardized output, or mediator.",&[&energy]);
    }
    graph.add("NormalizationOffGain","measurement",ACTIVE,"Actual fitted off coefficient at clock32 minus same-panel clock0 off coefficient, preventing raw initial-function differences from being mislabeled learned gain.",&["OffCoeff_32","OffCoeff_0"]);
    graph.add("NormalizationMatchedInitWitness","guard",ACTIVE,"Verify bit-identical named initial parameters and common affine shapes within every matched seed block; same shape across A/B/C.",&["NamedInitialTensors","InitialMoments"]);
    graph.add("NormalizationDataOrderWitness","guard",ACTIVE,"Verify all actual common ordered unique Train inputs and cursor, independent of teacher chart/N policy.",&["OrderedBatchStream","TrainingInputs"]);
    graph.add("NormalizationCheckpointWitness","guard",ACTIVE,"Native capture and independent verification bind the actual initial and trained checkpoints, same evaluation panel, completed work and declared policy.",&["InitialState","LearnedState","EvalPanel","ActualWork","NormPolicy"]);
    graph.add("NormalizationRiskIdentityWitness","guard",ACTIVE,"Independent actual finite Gram fit and two-clock decomposition: risk=in-template error+orthogonal residual within tolerance.",&["Mse_0","TemplateError_0","TemplateResidual_0","Mse_32","TemplateError_32","TemplateResidual_32","Gram"]);
    graph.add("NormalizationMaskWitness","guard",ACTIVE,"Each of the actual two forwards per arm checks all 98,304 forbidden LL2 attention entries zero; same support across both clocks and all policies.",&["InitialEvaluationTape","EvalAttentionProbability1","EvalAttentionProbability2","EvaluationLayerSupport"]);
    for treatment in ["NormPolicy", "TeacherChart"] {
        graph.no_path(treatment, "NamedInitialTensors");
        graph.no_path(treatment, "OrderedBatchStream");
        graph.no_path(treatment, "EvalPanel");
    }
    graph.no_path("LearnedState", "Predictions_0");
    graph.no_path("NormPolicy", "TrainingLayerSupport");
    graph.no_path("NormPolicy", "EvaluationLayerSupport");
    graph.no_path("NormalizationFinalSiteMeanEnergyFraction_32", "Mse_32");
    graph.no_path(
        "NormalizationFirstSiteMeanEnergyFraction_32",
        "NormalizationFinalSiteMeanEnergyFraction_32",
    );
    graph
}

fn step(mut graph: Graph) -> Graph {
    unpair(&mut graph);
    graph.remove("TrainingPairResidual");
    normalization_rules(&mut graph);
    for layer in 1..=2 {
        let tape = format!("ForwardTape{layer}");
        graph.edge("ChannelMeanProjection", &tape);
        graph.edge("NormalizerDenominatorRule", &tape);
        graph.adjust(&tape,"mechanism","Actual block analytical forward with pre-attention and pre-FFN normalization tapes, selected channel numerator and denominator, frozen support; backward uses the same tape and policy.");
    }
    graph.add("TrainingFinalNormalizationTape","mechanism",ACTIVE,"Fifth actual row normalization before readout, storing raw input statistics, selected center/denominator rule and affine standardized output required for analytical backward.",&["SelectedFinalTrainingState","State_t","ArchitectureSpec","ChannelMeanProjection","NormalizerDenominatorRule"]);
    for child in [
        "TrainingPrediction",
        "FinalHiddenGradient",
        "ReadoutGradient",
    ] {
        unlink(&mut graph, "SelectedFinalTrainingState", child);
        graph.edge("TrainingFinalNormalizationTape", child);
    }
    graph.adjust("FinalHiddenGradient","mechanism","Analytical readout and final-normalization backward derivative to selected last block, respecting centered/full second moment derivative direction (B uses x/s, A/C use standardized direction).");
    graph.adjust(
        "TrainingPrediction",
        "mechanism",
        "Actual readout of final normalized active last-block output; no projection.",
    );
    graph
}

pub(super) fn run(base: &Path, cli: &Path, path: &Path) {
    fs::create_dir(path).unwrap();
    let old = Graph::load(base, "q12-selective");
    let old_step = Graph::load(base, "q12-step-template");
    assert_eq!((old.nodes.len(), old.arrows.len()), (82, 159));
    assert_eq!((old_step.nodes.len(), old_step.arrows.len()), (60, 109));
    let normalized = fold(old.clone());
    let normalized_step = step(old_step.clone());
    let mut counts = String::from(
        "context\tModel12 grammar source vertices\tModel12 grammar source arrows\tnew vertices\tnew arrows\tadded vertices\tretired context vertices\tchanged inherited descriptions\tnew arrows\tretired context arrows\n",
    );
    let mut delta = String::from("context\tchange\tfirst\tsecond\n");
    let mut nodes = String::from("context\tvertex\trole\tactivation\tphysical_meaning\n");
    let mut edges = String::from("context\tfrom\tto\tdependency_type\tchild_mechanism\n");
    for (name, prior, new) in [
        ("q4-normalization", &old, &normalized),
        ("q4-normalization-step", &old_step, &normalized_step),
    ] {
        new.order();
        let added: Vec<_> = new
            .nodes
            .keys()
            .filter(|n| !prior.nodes.contains_key(*n))
            .collect();
        let removed: Vec<_> = prior
            .nodes
            .keys()
            .filter(|n| !new.nodes.contains_key(*n))
            .collect();
        let changed: Vec<_> = new
            .nodes
            .keys()
            .filter(|n| prior.nodes.get(*n).is_some_and(|d| d != &new.nodes[*n]))
            .collect();
        let ae: Vec<_> = new.arrows.difference(&prior.arrows).collect();
        let re: Vec<_> = prior.arrows.difference(&new.arrows).collect();
        counts.push_str(&format!(
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            prior.nodes.len(),
            prior.arrows.len(),
            new.nodes.len(),
            new.arrows.len(),
            added.len(),
            removed.len(),
            changed.len(),
            ae.len(),
            re.len()
        ));
        for (label, list) in [
            ("add vertex", added),
            ("retire from this context, not history", removed),
            ("change context description", changed),
        ] {
            for n in list {
                delta.push_str(&format!("{name}\t{label}\t{n}\t-\n"));
            }
        }
        for (label, list) in [("add arrow", ae), ("retire context arrow", re)] {
            for (a, b) in list {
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
        write(path, &format!("{name}.admg"), &new.admg());
    }
    write(path, "delta-counts.tsv", &counts);
    write(path, "graph-delta.tsv", &delta);
    write(path, "node-registry.tsv", &nodes);
    write(path, "edge-registry.tsv", &edges);
    let query = Query {
        name: "normalization-joint",
        graph: "q4-normalization",
        regime: "assigned",
        outcomes: &[
            "NormalizationOffGain",
            "AlongCoeff_32",
            "OffCoeff_32",
            "NormalizationTargetPerpendicular_32",
            "Mse_32",
            "TemplateError_32",
            "TemplateResidual_32",
            "NormalizationFirstSiteMeanEnergyFraction_32",
            "NormalizationFinalSiteMeanEnergyFraction_32",
        ],
        actions: &["NormPolicy", "TeacherChart"],
        conditions: &[],
        guards: &[
            "NormalizationMatchedInitWitness",
            "NormalizationDataOrderWitness",
            "NormalizationCheckpointWitness",
            "PanelExclusion",
            "NormalizationRiskIdentityWitness",
            "NormalizationMaskWitness",
            "GramGate",
        ],
        resource: &["ActualWork", "ActiveParameterCount"],
    };
    compile(&normalized, &query, path, cli);
    let header = fs::read_to_string(base.join("graphs/GraphObligations.lean")).unwrap();
    let checks = [
        (
            "q4-normalization",
            &normalized,
            &[
                ("NormPolicy", "NamedInitialTensors"),
                ("NormPolicy", "OrderedBatchStream"),
                ("NormPolicy", "EvalPanel"),
                ("TeacherChart", "NamedInitialTensors"),
                ("TeacherChart", "OrderedBatchStream"),
                ("TeacherChart", "EvalPanel"),
                ("LearnedState", "Predictions_0"),
                ("NormPolicy", "TrainingLayerSupport"),
                ("NormPolicy", "EvaluationLayerSupport"),
                ("NormalizationFinalSiteMeanEnergyFraction_32", "Mse_32"),
                (
                    "NormalizationFirstSiteMeanEnergyFraction_32",
                    "NormalizationFinalSiteMeanEnergyFraction_32",
                ),
            ][..],
        ),
        ("q4-normalization-step", &normalized_step, &[][..]),
    ];
    write(
        path,
        "NormalizationObligations.lean",
        &lean_cert(&header, &checks),
    );
    println!(
        "{counts}PASS: Q4 actual assigned normalization scope and structural separation; original Q3/Q12 output untouched."
    );
}
