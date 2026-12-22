# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test |
|---|---|---|
| T-001 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` | `tests/test_network_training.py::test_training_is_reproducible_for_one_seed` (planned) |
| T-002 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` | `tests/test_network_training.py::test_a_budget_of_one_epoch_for_ten_epochs_refuses_and_stores_nothing` (planned) |
| T-003 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002` | `tests/test_network_training.py::test_export_manifest_lists_layers_shapes_and_digests` (planned) |

## Row test entries

- `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`: `tests/test_network_training.py::test_training_is_reproducible_for_one_seed` (planned, L1) trains a small perceptron twice with one seed and compares the weights digests; the budget test sets one epoch for ten and expects the refusal.
- `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`: `tests/test_network_training.py::test_export_manifest_lists_layers_shapes_and_digests` (planned, L1) exports a trained perceptron and compares the manifest with its description layer by layer; further tests in the same file cover each refusal (a six-sample and a four-sample dataset, a ragged row, a malformed or path-like weights reference, a tampered weights file) and the golden weights digest vector.
- `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003`: rollup; it closes with the tests of its children.
- `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004`: rollup; it closes with the tests of its children.
- `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005`: rollup; it closes with the tests of its children.
- `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006`: rollup; it closes with the tests of its children.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001 (DESCRIPTION_INVALID, DATASET_INVALID and OPERATOR_NOT_TRAINABLE; one test per dataset cause) | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001 (DATASET_NOT_FOUND) | n/a: each call writes a file named by its digest and two runs of one input write identical bytes | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001 (an over-budget run stores nothing, and the weights file is renamed in one step) | n/a: one seed gives one weights digest | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001 (BUDGET_EXCEEDED) | n/a: the data reference is confined to the data root by the path policy | n/a: the result fields are new |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002 (DESCRIPTION_INVALID) | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002 (WEIGHTS_NOT_FOUND, including a malformed reference and a digest mismatch) | n/a: the export file is named by its digest | n/a: the export is written to a staging file and renamed | n/a: the same weights give the same digests | n/a: the export of 1 million parameters is bounded by file size | n/a: the export holds no path and no credential | n/a: the manifest has no version field and a new field is a new row |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003. | n/a: the row holds no shared state. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the check is bounded by the vector count. | n/a: the connector checks no principal here. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the work is bounded by the sample count. | n/a: the connector checks no principal here. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005` | n/a: the row takes no caller input. | n/a: the row reads only its arguments. | n/a: the record is built from local files. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the build has no wait. | n/a: the connector checks no principal here. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006` | n/a: the row takes no caller input. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006 (the declaration lists the class once). | n/a: the declaration is static data. | n/a: the declaration loads whole or fails closed. | n/a: loading is repeatable. | n/a: loading has no wait. | n/a: the read follows the scope of the declaration. | n/a: no stored format changes. |
