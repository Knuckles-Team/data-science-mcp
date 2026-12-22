# Seam: training and export as the design engine uses them

Provider: data-science-mcp CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
Provider: data-science-mcp CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
Consumer: medulla MEDULLA-NETWORK-DESIGN-R004.2

## Wire shape

The caller sends the canonical description, its digest, a data set reference, `epochs`, the budget `{max_epochs, max_seconds, max_memory_mb}` and a seed to `network_train`. The result holds `weights_ref`, `weights_digest`, `description_digest`, `data_set_digest`, `held_out_accuracy_ppm` (integer 0 to 1000000), `held_out_samples`, `epochs_run`, `curve_digest` and `seed`. `network_export` returns `export_ref`, `manifest`, `manifest_digest` and `weights_digest`. The design engine records the accuracy as a measured value with the data set digest and the export digests as the digests of the trained export.

## Refusal codes

`BUDGET_EXCEEDED`, `DESCRIPTION_INVALID`, `DATASET_NOT_FOUND`, `DATASET_INVALID`, `OPERATOR_NOT_TRAINABLE` and `WEIGHTS_NOT_FOUND` are connector refusals; on every refusal the connector stores nothing. The engine decides what a refusal does to its record. `ACCURACY_BELOW_REQUIREMENT` is raised by the engine, not by the connector.

## Authoritative types

The request and result fields are authoritative here (`data_science_mcp/network_training.py`, new). The engine type is `AccuracyReport` in `crates/medulla-network/src/accuracy.rs` (new in the engine).

## Test vectors

`tests/vectors/network_training_passing.json` and `tests/vectors/network_training_below_bound.json` hold a result with its accuracy above and below a bound. The engine tests in `crates/medulla-network/tests/vectors/` load the same files.
