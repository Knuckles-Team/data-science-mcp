# Seam: the choice of a forecasting model

Provider: medulla MEDULLA-DECISION-ENGINE-R910.5
Consumer: data-science-mcp CONN-DATA-SCIENCE-MCP-R013

## Wire shape

The connector sends `Method::Decide` with the question `forecast_model`. The request holds the graph, the series kind `{domain, step_ms, seasonal_period}` and the offered models, each `{model_id, weights_digest, licence_class}`. The answer is a ranked advisory with a resolution id. It lists only legal models. The connector runs the first ranked model that it can run and falls back to the seasonal naive baseline when the engine is absent, abstains or fails.

## Refusal codes

`FORECAST_LICENCE_REFUSED` names a model whose licence class the tenant use forbids. `FORECAST_MODEL_UNKNOWN` names an offered model with no weights digest. The connector treats an abstention as the seasonal naive baseline.

## Authoritative types

The request builder is `forecast_model_request` in `medulla/decision_client.py` of the engine's Python client. The model protocol is `Forecaster` in `data_science_mcp/forecasting/models.py` (new).

## Test vectors

The served test named by `MEDULLA-DECISION-ENGINE-R910.9` holds the request and answer vectors. `tests/test_forecast_choice.py` proves the connector side against them.
