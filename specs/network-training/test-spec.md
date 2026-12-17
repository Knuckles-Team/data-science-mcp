# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Test specification

Governing spec: [spec.md](spec.md).

Test contract for the rows of `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING`. Each test names its row and the scenario it proves.

## Positive and negative

- **T-001** (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`): Tests train a small perceptron twice with one seed and compare digests. They also set a budget of one epoch with ten epochs needed. (`tests/test_network_training.py::test_training_stops_with_budget_exceeded_and_is_reproducible_for_one_seed`) (planned).
- **T-002** (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`): Tests export a trained perceptron and compare the manifest with its description layer by layer. (`tests/test_network_training.py::test_export_manifest_lists_layers_shapes_and_digests`) (planned).
- **T-003** (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003`): Tests corrupt one tensor byte after the export, run `network_reload_check` on the stored file and expect the refusal. (`tests/test_network_training.py::test_a_corrupted_tensor_file_refuses_export_reload_differs`) (planned).
- **T-004** (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004`): Tests quantize a trained perceptron to 8 bits and compare the manifest format and the reported accuracy. (`tests/test_network_training.py::test_quantized_export_names_its_format_and_reports_measured_accuracy`) (planned).
- **T-005** (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005`): A test recomputes each digest from the files and compares it with the record. (`tests/test_network_training.py::test_training_record_digests_match_the_files`) (planned).
- **T-006** (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006`): A test reads the declaration and asserts the class `ml_training` with the sensitivity write. (`tests/test_capability_declaration.py::test_the_connector_declares_the_ml_training_class_with_write_sensitivity`) (planned).

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001. | n/a: the data reference follows the path policy of the connector. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002. | n/a: the row holds no shared state. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the writer takes no external wait. | n/a: the export root follows the path policy. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003. | n/a: the row holds no shared state. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the check is bounded by the vector count. | n/a: the connector checks no principal here. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004` | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the work is bounded by the sample count. | n/a: the connector checks no principal here. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005` | n/a: the row takes no caller input. | n/a: the row reads only its arguments. | n/a: the record is built from local files. | n/a: the row returns a value or refuses. | n/a: a repeat with the same input gives the same result. | n/a: the build has no wait. | n/a: the connector checks no principal here. | n/a: no stored format changes. |
| `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006` | n/a: the row takes no caller input. | CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006 (the declaration lists the class once). | n/a: the declaration is static data. | n/a: the declaration loads whole or fails closed. | n/a: loading is repeatable. | n/a: loading has no wait. | n/a: the read follows the scope of the declaration. | n/a: no stored format changes. |
