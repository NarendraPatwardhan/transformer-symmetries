# Transformer symmetry inquiry

> **Public research mirror:** the private research framework, owner-side acquisition/runtime integration, and raw owner-only evidence are not included. Historical scientific observations and numerical source are retained with disclosed provenance redactions. Raw machine solver traces and their hash manifests are withheld throughout history. The public gate covers only the independent trainer and oracle; historical full-suite results are not a claim that the original private workflow can be rebuilt or replayed here.

- [INQUIRY.md](INQUIRY.md) is the human-owned scientific charter.
- [RESEARCHER.md](RESEARCHER.md) is the provider-neutral researcher contract.
- [FRAMEWORK_PIN.md](FRAMEWORK_PIN.md) records the explicit prospective compatibility pin amendment.
- [CALIBRATION.md](CALIBRATION.md) records the bounded public CPU calibration envelope.
- [CALIBRATION_RESULTS.md](CALIBRATION_RESULTS.md) reports the actual measured public CPU feasibility calibration with private source and outcome identities withheld.
- [research/initial/SEED.md](research/initial/SEED.md) is the new model-led initial causal model and first discriminating query candidate.
- [research/initial/OBSERVED.md](research/initial/OBSERVED.md) reports the actual first query, contrast, discrepancy and scoped evidence.
- [research/revision-001-candidate/PROPOSAL.md](research/revision-001-candidate/PROPOSAL.md) records the first discrepancy-driven model revision and reviewed next query proposal.
- [oracle/ORACLE.md](oracle/ORACLE.md) explains the independent mathematical and metric oracle.
- [trainer/TRAINER.md](trainer/TRAINER.md) explains the actual f32 CPU reference,
  handwritten backward pass, deterministic data, optimizer and checkpoint wire.

This directory is an independent Git/Bazel workspace. It does not modify
or depend on a moving framework checkout. Its scientific framework pin
is in the inquiry charter. The current native reference and its public
development checks are not yet a registered scientific training study
or protected sealed-verification worker. The original private runtime implemented separate worker/evaluator execution; it is deliberately not distributed in this mirror. Historical capture and calibration are not a finite CIR likelihood.

The original private checkout used a broader scientific gate. The release intentionally exposes only the independent public trainer/oracle correctness gate, with the pinned Bazel 9.3.2 toolchain:

    bazel test //:public_checks --lockfile_mode=error

This release has not independently rebuilt or executed those public targets.

A fixed public development correctness smoke can be run separately:

    bazel run //trainer:development_smoke --lockfile_mode=error

Do not use it as discovery/confirmation evidence.

## Public release scope

See [PUBLIC_RELEASE.md](PUBLIC_RELEASE.md) for what was disclosed, what remains private, and how the historical commits were mirrored.
