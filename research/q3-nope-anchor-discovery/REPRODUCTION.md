# Reproduction and immutable evidence

The exact actual source, four seed commitments, twenty-four native plan identities, independent review, compiled scope and forecast were retained before the owner-granted executions. Today's public commits reproduce selected source and protocol documents **after** the acquisition; their dates do not purport to be an earlier public preregistration. The authority amendment preceded every actual slot. Raw protected inputs, full checkpoints, owner credentials/custody paths and protected assignment IDs are not included. The independent aggregate contains each of four matched-block values for every registered contrast and each training/evaluator profile, without seed preimages.

The public native instrument can be built with `bazel build -c opt //trainer:nope_anchor`; `bazel-bin/trainer/nope_anchor check` verifies every profile's masks, shared initialization, homogeneous compensation, own-mode frozen replay and finite-difference gradient coordinates. The actual owner used the exact optimized Rust build and the independent framework wire/scorer; the native code is public and does not depend on private APIs for its mathematics.

For an independent local reproduction (new runs, not the original acquisition), construct four independent seed files, each containing exactly:
```
Q3-ANCHOR-SEEDS-v1
<initialization unsigned integer in decimal>
<training unsigned integer in decimal>
```
with a trailing newline. For each block 0..3, write six exact specs:
```
Q3-ANCHOR-SPEC-v1
slot=<block*6+ordinal>
block=<block>
depth=<2 for ordinals 0..2; 4 for ordinals 3..5>
anchor=<withheld, single, compensated indexed by ordinal%3>
seed-sha256=<SHA256 of that block's exact seed file>
```
also with a trailing newline. `nope_anchor train SPEC SEEDS > checkpoint` and `nope_anchor evaluate SPEC SEEDS checkpoint > panel.tsv` reproduce the native numerical program; the terminal predictions are float32 bit patterns in the three complete 256-row panels. The two homogeneous inputs per mode additionally expose first-block anchor masses and normalized features entering block two. The actual scientific experiment did not use this documentation as external permission to run additional slots.

The [released aggregate](VERIFIED_AGGREGATE.json) and `node decompose.cjs VERIFIED_AGGREGATE.json` reproduce our controlled arithmetic contrast decomposition, not an independent rerun of the models. The actual protected source and receipt checks were separately retained and independently verified.
