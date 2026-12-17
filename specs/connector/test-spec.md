# CONN-DATA-SCIENCE-MCP — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Level | Setup and input | Expected observation | Evidence |
|---|---|---|---|---|---|
| T-001 | FR-001 | Unit | Mocked HTTP | the adapter receives the compute scopes, the client is returned, and an unconfigured engine is probed once and logged by error type only. | `tests/test_engine_connection.py` |
| T-002 | FR-002 | Unit | Engine settings from the environment | the signed context carries the configured audience. | `tests/test_engine_audience.py` |

## Negative and boundary cases

The tests cover the error path that each row names.

## Quality and release proof

Run `pytest -q`. The served proof is the fleet acceptance check through the gateway.

## Rows awaiting bound tests
- `CONN-DATA-SCIENCE-MCP-R003`: planned proof `tests/test_distilled_scores.py::test_tool_uploads_median_scores_with_bounds`. Expected: A recording uploader receives the median 16-bit fixed-point score with minimum and maximum bounds per document.. Refusal: An unknown scorer_id is refused with SCORER_UNKNOWN and nothing is uploaded..

## Forecast rows

- `CONN-DATA-SCIENCE-MCP-R010`: `tests/test_forecast_tool.py::test_each_model_returns_a_monotone_quantile_matrix_and_the_baselines_always_run` (planned) and `::test_a_missing_extra_refuses_model_unavailable` (planned).
- `CONN-DATA-SCIENCE-MCP-R011`: `tests/test_forecast_backtest.py::test_changing_a_later_value_never_changes_an_earlier_origin` (planned) and `::test_a_short_series_refuses`.
- `CONN-DATA-SCIENCE-MCP-R012`: `tests/test_forecast_weights.py::test_a_changed_file_is_refused_by_digest` (planned), `::test_non_commercial_weights_are_refused_under_commercial_use` (planned) and `::test_an_unknown_licence_is_refused_under_commercial_use` (planned).
- `CONN-DATA-SCIENCE-MCP-R013`: `tests/test_forecast_choice.py::test_an_absent_engine_falls_back_to_seasonal_naive_and_a_ranked_model_runs` (planned).
- `CONN-DATA-SCIENCE-MCP-R014`: `tests/test_forecast_store.py::test_each_result_becomes_one_record_and_a_lookahead_is_refused` (planned).
- `CONN-DATA-SCIENCE-MCP-R015`: `tests/test_forecast_served.py::test_the_choice_follows_the_backtest_through_the_registered_tools` (planned).

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-DATA-SCIENCE-MCP-R010` | CONN-DATA-SCIENCE-MCP-R010 (FORECAST_QUANTILES_INVALID and FORECAST_SERIES_TOO_SHORT). | CONN-DATA-SCIENCE-MCP-R010 (FORECAST_MODEL_UNAVAILABLE for a missing extra). | n/a: each call is independent and the models hold no shared state. | CONN-DATA-SCIENCE-MCP-R010 (one failed model returns its refusal and the others still return). | n/a: the tool is read-only and a retry returns the same result. | CONN-DATA-SCIENCE-MCP-R010 (FORECAST_BATCH_TOO_LARGE). | n/a: the tool runs under the caller's signed context and reads no stored data. | n/a: the result fields are new. |
| `CONN-DATA-SCIENCE-MCP-R011` | CONN-DATA-SCIENCE-MCP-R011 (FORECAST_SERIES_TOO_SHORT). | CONN-DATA-SCIENCE-MCP-R010 (the backtest runs the same models). | n/a: each call is independent. | n/a: the call returns all origins or a refusal. | n/a: a fixed seed gives the same bytes. | CONN-DATA-SCIENCE-MCP-R011 (FORECAST_MAX_ORIGINS bounds the work). | n/a: no stored data is read. | n/a: a new tool. |
| `CONN-DATA-SCIENCE-MCP-R012` | CONN-DATA-SCIENCE-MCP-R012 (FORECAST_LICENCE_REFUSED for a class the declared use forbids). | CONN-DATA-SCIENCE-MCP-R012 (a missing manifest entry refuses FORECAST_MODEL_UNAVAILABLE). | n/a: the file is read only. | CONN-DATA-SCIENCE-MCP-R012 (a half-staged file fails its digest). | n/a: the check repeats identically. | n/a: the digest is computed in chunks and bounded by file size. | n/a: no principal data is read. | CONN-DATA-SCIENCE-MCP-R012 (a new model is a new manifest entry and an old digest stays valid). |
| `CONN-DATA-SCIENCE-MCP-R013` | CONN-DATA-SCIENCE-MCP-R013 (an unknown ranked model falls back). | CONN-DATA-SCIENCE-MCP-R013 (an absent engine falls back to seasonal naive). | n/a: the choice reads one engine snapshot. | CONN-DATA-SCIENCE-MCP-R013 (a failed engine call falls back). | n/a: the engine answer is replayable by its resolution id. | n/a: the engine call has the SDK timeout. | n/a: the engine applies tenant visibility. | n/a: the question id is new. |
| `CONN-DATA-SCIENCE-MCP-R014` | CONN-DATA-SCIENCE-MCP-R014 (FORECAST_LOOKAHEAD and FORECAST_RECORD_INVALID). | CONN-DATA-SCIENCE-MCP-R010 (a result must exist before it is stored). | n/a: the engine writes by record digest. | CONN-DATA-SCIENCE-MCP-R014 (a refused record is reported and the rest of the batch is stored). | CONN-DATA-SCIENCE-MCP-R014 (the tool is idempotent by record digest). | n/a: the batch is bounded by R010. | n/a: the engine applies the caller's tenant. | n/a: the record version is the engine's. |
| `CONN-DATA-SCIENCE-MCP-R015` | n/a: the fixture is built at run time. | n/a: the test builds its own series. | n/a: the test is serial. | n/a: the test asserts each outcome in turn. | n/a: the test reruns from a clean store. | n/a: the fixture is small. | n/a: the test runs under one signed context. | n/a: the test needs no upgrade. |
