# Seam: forecast record ingest

Provider: medulla MEDULLA-DECISION-ENGINE-R910.8
Consumer: data-science-mcp CONN-DATA-SCIENCE-MCP-R014

## Wire shape

The connector maps each forecast result to one `ForecastRecord` and sends the batch through `Method::SourceIngest`. A record holds the series, the cut-off, the last input time, the step, the horizon, the quantile levels and values, the model id, the weights digest, the licence class and id, the provenance and the origin (`live` or `backtest`). A backtest sends one record per origin.

## Refusal codes

`FORECAST_RECORD_INVALID` names a non-monotone quantile row, a bad level list or a malformed digest. `FORECAST_LOOKAHEAD` names an input that ends after the cut-off. The connector reports a refused record and never retries it unchanged.

## Authoritative types

`ForecastRecord` in `crates/medulla-types/src/series_forecast.rs` of the engine (new). The mapping is `to_records` in `data_science_mcp/forecasting/store.py` (new).

## Test vectors

The tests named by `MEDULLA-DECISION-ENGINE-R910.1` and `tests/test_forecast_store.py` hold the vectors.
