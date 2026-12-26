# CONN-DATA-SCIENCE-MCP — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Level | Setup and input | Expected observation | Evidence |
|---|---|---|---|---|---|
| T-001 | FR-001 (`CONN-DATA-SCIENCE-MCP-R001`) | Unit | Mocked HTTP | the adapter receives the compute scopes, the client is returned, and an unconfigured engine is probed once and logged by error type only. | `tests/test_engine_connection.py` |
| T-002 | FR-002 (`CONN-DATA-SCIENCE-MCP-R002`) | Unit | Engine settings from the environment | the signed context carries the configured audience. | `tests/test_engine_audience.py` |

## Negative and boundary cases

The tests cover the error path that each row names.

## Quality and release proof

Run `pytest -q`. The served proof is the fleet acceptance check through the gateway.

## Rows awaiting bound tests
- `CONN-DATA-SCIENCE-MCP-R003`: planned proof `tests/test_distilled_scores.py::test_tool_uploads_median_scores_with_bounds`. Expected: A recording uploader receives the median 16-bit fixed-point score with minimum and maximum bounds per document.. Refusal: An unknown scorer_id is refused with SCORER_UNKNOWN and nothing is uploaded..

## Row test entries

- `CONN-DATA-SCIENCE-MCP-R004`: `tests/test_scion_0_16.py::test_the_scion_sdk_0_16_line_is_served` — parses pyproject.toml, asserts every scion-sdk requirement holds >=0.16.0,<0.17, reads uv.lock for a resolved 0.16.x scion-sdk, and imports the SDK RefusalError the served refusals ride on.
- `CONN-DATA-SCIENCE-MCP-R010`: `tests/test_forecast_tool.py::test_each_model_returns_a_monotone_quantile_matrix_and_the_baselines_always_run` (planned, L1) and the two other tests of the row prove the matrix, the missing extra and the invalid inputs.
- `CONN-DATA-SCIENCE-MCP-R011`: `tests/test_forecast_backtest.py::test_changing_a_later_value_never_changes_an_earlier_origin` (planned, L1) changes the last value and compares every earlier origin byte for byte.
- `CONN-DATA-SCIENCE-MCP-R012`: `tests/test_forecast_weights.py::test_a_changed_file_is_refused_by_digest` (planned, L1) flips one byte of a staged file.
- `CONN-DATA-SCIENCE-MCP-R013`: `tests/test_forecast_choice.py::test_an_absent_engine_falls_back_to_seasonal_naive_and_a_ranked_model_runs` (planned, L2) uses a stub engine that answers, abstains and is absent in turn.
- `CONN-DATA-SCIENCE-MCP-R014`: `tests/test_forecast_store.py::test_each_result_becomes_one_record_and_a_lookahead_is_refused` (planned, L2) sends a batch with one look-ahead record.
- `CONN-DATA-SCIENCE-MCP-R015`: `tests/test_effects.py::test_every_served_tool_has_its_declared_effect` — the effect table over every served tool; `tests/test_effects.py::test_a_destructive_tool_needs_an_approval` — each destructive tool refuses an unapproved call; `tests/test_effects.py::test_a_document_read_serves_named_fields`.
- `CONN-DATA-SCIENCE-MCP-R016`: `tests/test_data_root_paths.py::test_a_dataset_path_is_confined`, `::test_the_pretrain_data_paths_are_confined`, `::test_a_trainer_path_option_is_confined`, `::test_the_tokenizer_output_is_confined` — each path a tool takes refuses an absolute, a parent and a linked escape; `::test_every_text_parameter_is_classified` and `::test_tool_modules_touch_files_only_through_the_loader` fail on a path that bypasses the loader.
- `CONN-DATA-SCIENCE-MCP-R017`: `tests/test_sandbox_startup.py::test_a_sandbox_interpreter_loads_no_serving_module` — each sandbox role loads no serving module; `::test_a_module_imports_on_its_own` — no module depends on the package root to order imports; `::test_the_package_still_serves_its_connector`.
- `CONN-DATA-SCIENCE-MCP-R018`: planned L3 `tests/kernels/test_verifier_deadlines.py::test_a_slow_start_does_not_count_against_the_kernel`.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-DATA-SCIENCE-MCP-R004` | n/a: the row reads a manifest and a lock, it takes no input | n/a: the dependency set is fixed by pyproject.toml | n/a: resolution is single-threaded at build time | n/a: the manifest and the lock resolve whole or not at all | n/a: reading them is a pure read | n/a: no I/O beyond the local files | n/a: the row holds no credential | `CONN-DATA-SCIENCE-MCP-R004` (the bound test fails when a pin leaves the 0.16 line or the lock resolves another line) |
| `CONN-DATA-SCIENCE-MCP-R010` | CONN-DATA-SCIENCE-MCP-R010 (FORECAST_QUANTILES_INVALID and FORECAST_SERIES_TOO_SHORT) | CONN-DATA-SCIENCE-MCP-R010 (FORECAST_MODEL_UNAVAILABLE for a missing extra) | n/a: each call is independent and the models hold no shared state | CONN-DATA-SCIENCE-MCP-R010 (one failed model returns its refusal and the others still return) | n/a: the tool is read-only and a retry returns the same result | CONN-DATA-SCIENCE-MCP-R010 (FORECAST_BATCH_TOO_LARGE) | n/a: the tool runs under the caller's signed context and reads no stored data | n/a: the result fields are new |
| `CONN-DATA-SCIENCE-MCP-R011` | CONN-DATA-SCIENCE-MCP-R011 (FORECAST_SERIES_TOO_SHORT) | CONN-DATA-SCIENCE-MCP-R010 (the backtest runs the same models) | n/a: each call is independent | CONN-DATA-SCIENCE-MCP-R011 (the call returns all origins or a refusal) | n/a: a fixed seed gives the same bytes | CONN-DATA-SCIENCE-MCP-R011 (FORECAST_MAX_ORIGINS bounds the work) | n/a: no stored data is read | n/a: a new tool |
| `CONN-DATA-SCIENCE-MCP-R012` | CONN-DATA-SCIENCE-MCP-R012 (FORECAST_LICENCE_REFUSED for a class the declared use forbids) | CONN-DATA-SCIENCE-MCP-R012 (a missing manifest entry refuses FORECAST_MODEL_UNAVAILABLE) | n/a: the file is read only | CONN-DATA-SCIENCE-MCP-R012 (a half-staged file fails its digest) | n/a: the check repeats identically | n/a: the digest is computed in chunks and bounded by file size | n/a: no principal data is read | CONN-DATA-SCIENCE-MCP-R012 (a new model is a new manifest entry and an old digest stays valid) |
| `CONN-DATA-SCIENCE-MCP-R013` | CONN-DATA-SCIENCE-MCP-R013 (an unknown ranked model falls back) | CONN-DATA-SCIENCE-MCP-R013 (an absent engine falls back to seasonal naive) | n/a: the choice reads one engine snapshot | CONN-DATA-SCIENCE-MCP-R013 (a failed engine call falls back) | n/a: the engine answer is replayable by its resolution id | n/a: the engine call has the SDK timeout | n/a: the engine applies tenant visibility | n/a: the question id is new |
| `CONN-DATA-SCIENCE-MCP-R014` | CONN-DATA-SCIENCE-MCP-R014 (FORECAST_LOOKAHEAD and FORECAST_RECORD_INVALID) | CONN-DATA-SCIENCE-MCP-R010 (a result must exist before it is stored) | n/a: the engine writes by record digest | CONN-DATA-SCIENCE-MCP-R014 (a refused record is reported and the rest of the batch is stored) | CONN-DATA-SCIENCE-MCP-R014 (the tool is idempotent by record digest) | n/a: the batch is limited to 10000 records | n/a: the engine applies the caller's tenant | n/a: the record version is the engine's |
| `CONN-DATA-SCIENCE-MCP-R015` | `CONN-DATA-SCIENCE-MCP-R015` (an unapproved destructive call is refused) | n/a: the declaration needs only the pinned SDK | n/a: each call is judged alone | n/a: the approval is checked before any effect | `CONN-DATA-SCIENCE-MCP-R015` (a repeated call is judged again) | n/a: the row sets no limit | `CONN-DATA-SCIENCE-MCP-R015` (approval_required without an approval reference) | `CONN-DATA-SCIENCE-MCP-R015` (a new tool fails the pinned count until it is classified) |
| `CONN-DATA-SCIENCE-MCP-R016` | `CONN-DATA-SCIENCE-MCP-R016` (DATA_PATH_REFUSED) | n/a: the loader needs only the standard library | n/a: each call is judged alone | n/a: every path is checked before any file is opened | `CONN-DATA-SCIENCE-MCP-R016` (a repeated call is judged again) | n/a: the row sets no limit | `CONN-DATA-SCIENCE-MCP-R016` (an approved call is still confined) | `CONN-DATA-SCIENCE-MCP-R016` (a new string parameter fails until it is classified) |
| `CONN-DATA-SCIENCE-MCP-R017` | n/a: the row takes no input | n/a: the dependency set does not change | n/a: each interpreter imports on its own | n/a: an import either succeeds or the interpreter exits | n/a: the row holds no state to retry | `CONN-DATA-SCIENCE-MCP-R017` (the existing limits are unchanged and now cover less loading) | n/a: the row grants no access | `CONN-DATA-SCIENCE-MCP-R017` (`data_science_mcp.connector` resolves as before) |
| `CONN-DATA-SCIENCE-MCP-R018` | CONN-DATA-SCIENCE-MCP-R018 (a forged report is refused) | CONN-DATA-SCIENCE-MCP-R018 (a process that never reports is ended) | n/a: one check has one process | CONN-DATA-SCIENCE-MCP-R018 (an ended check leaves no process) | CONN-DATA-SCIENCE-MCP-R018 (the same kernel gives the same verdict) | CONN-DATA-SCIENCE-MCP-R018 (each part has its own limit) | CONN-DATA-SCIENCE-MCP-R018 (the kernel cannot send the report itself) | n/a: no stored form changes |
