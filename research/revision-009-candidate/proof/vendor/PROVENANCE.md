# Vendored public query-registry source

Only the pure mathematical registry used to generate the Model 9
query declaration transcript is vendored. Original file location:
`runtime/src/frozen_queries.rs`; SHA-256:
`d29647ca46af02aa23552df79b0ee22d113b1f71061488cfbfc073c14f42d603`.
The vendored bytes are unmodified. Its source-level `include_str!`
references are retained by a small internal mirrored directory containing
only the two public graph files, checked byte-for-byte against the public
originals before compilation. The directory naming reflects upstream
relative paths, not the inclusion of a runtime implementation.

The only imports of the registry are standard-library collections and a
result type alias supplied by the standalone `DumpQueries.rs` exporter.
It constructs graph/query/contrast/forecast declarations. It cannot launch
training or evaluation, authenticate an owner, open a panel, or read
private data. The exporter only writes explicit transcript files to an
argument-supplied output directory. No original runtime package, native
compiler, private framework library, executable, source receipt, model
checkpoint, holdout data, or empirical numeric output is required.
