# Seam: forecast record ingest

Provider: medulla MEDULLA-DECISION-ENGINE-R910.8
Provider: medulla MEDULLA-DECISION-ENGINE-R910.1
Consumer: data-science-mcp CONN-DATA-SCIENCE-MCP-R014

## Wire shape

The connector maps each result of the tool `forecast` or each origin of `forecast_backtest` to one `ForecastRecord` and sends the batch through `Method::SourceIngest`. The record holds `series_id`, `series_kind` (`{domain, step_ms, seasonal_period}`), `cutoff_ms`, `input_end_ms`, `step_ms`, `horizon_steps`, `quantile_levels`, `quantiles`, `model_id`, `weights_digest` (`sha256:` and 64 lowercase hex characters, or empty for a baseline that has no weights), `licence_class` (`permissive`, `non_commercial` or `unknown`), `licence_id`, `provenance` and `origin` (`live` or `backtest`). A backtest sends one record for each origin.

## Refusal codes

`FORECAST_RECORD_INVALID` names a non-monotone quantile row, a bad level list or a malformed digest. `FORECAST_LOOKAHEAD` names an input that ends after the cut-off. The connector refuses both before sending, reports a refused record and never retries it unchanged.

## Authoritative types

`ForecastRecord` in `crates/medulla-types/src/series_forecast.rs` (new in the engine). The mapping function is `to_records` in `data_science_mcp/forecasting/store.py` (new).

## Test vectors

The tests named by `MEDULLA-DECISION-ENGINE-R910.1` and `MEDULLA-DECISION-ENGINE-R910.8` hold the vectors. `tests/test_forecast_store.py` loads the same files.
