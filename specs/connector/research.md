# CONN-DATA-SCIENCE-MCP — Research

Sources were read at their primary location on 2026-12-17. Nothing was downloaded and nothing was run. The comparison of capabilities and the decisions on scoring and choice are in the engine spec `MEDULLA-DECISION-ENGINE` (`research.md`, section on series forecasts). This file holds what the model runtime needs.

## Grounding

- The only forecaster today is a small LSTM fitted per series: `data_science_mcp/training/deep_delegate.py::lstm_forecast` (:211) reached by the tool `deep_train_predict` in `data_science_mcp/mcp/mcp_deep_delegate.py`. Its band is the training residual standard deviation. `CONN-DATA-SCIENCE-MCP-R010` wraps it as one model.
- Classical forecasts (ARIMA, Holt-Winters, STL) run in the engine; the client method `mine_forecast` is in `medulla/client.py`. `CONN-DATA-SCIENCE-MCP-R010` calls it as `classical`.
- Forecast scoring today is Brier and Diebold-Mariano in `data_science_mcp/mcp/mcp_quant.py` (`quant_validation_brier_score`, `quant_validation_diebold_mariano`). The engine scores forecasts, so the connector adds none: `CONN-DATA-SCIENCE-MCP-R011`.
- Hosts: a commit of this repository requests the polars runtime-compat wheel for non-SIMD hosts, and some homelab nodes have no AVX2. `CONN-DATA-SCIENCE-MCP-R012` refuses cleanly when a runtime cannot start.
- Pretrained decoder-only forecasting model (paper https://arxiv.org/abs/2310.10688): about 200M parameters, univariate, point forecasts, training context 512, claim of near-supervised zero-shot accuracy on held-out benchmark groups, and a pretraining mix that includes public benchmark sets. The newest weights of its repository (https://github.com/google-research/timesfm) are non-commercial; the code and the weights of versions up to 2.5 are Apache-2.0. `CONN-DATA-SCIENCE-MCP-R012`.

## Assumptions

- A-1: A pretrained model helps only on some series. Status: decided D-1. Decision: the engine admits it per kind of series by backtest (`CONN-DATA-SCIENCE-MCP-R013`).
- A-2: A CPU is enough for the small case. Status: decided D-2. Decision: the tool runs on CPU by default and an accelerator is optional through `FORECAST_DEVICE` (`CONN-DATA-SCIENCE-MCP-R012`).
- A-3: Operators stage weights. Status: decided D-3. Decision: the tool never downloads; it loads a file only by digest (`CONN-DATA-SCIENCE-MCP-R012`).

## Gap sweep

- crud: CONN-DATA-SCIENCE-MCP-R014 (the only write is the idempotent record store)
- consumers: CONN-DATA-SCIENCE-MCP-R013 (any client reaches the tools through arbora; the engine is the chooser)
- config: CONN-DATA-SCIENCE-MCP-R010 (batch and context limits), CONN-DATA-SCIENCE-MCP-R012 (device and weights directory)
- docs: n/a: the tool descriptions and the quickstart are the documentation
- observability: n/a: the SDK traces each tool call and the provenance field names the model run
- security-privacy: CONN-DATA-SCIENCE-MCP-R012 (digest check before load; no secret in any field)
- performance: CONN-DATA-SCIENCE-MCP-R010 (batch input; one model load per call)
- deploy: CONN-DATA-SCIENCE-MCP-R012 (weights are staged, never bundled in the image)
- non-goals: n/a: training a forecaster and designing a network for a device belong to other specs; this spec only loads a finished file by digest

## Contradictions

- same-repo: none found; `CONN-DATA-SCIENCE-MCP-R001` keeps compute in the engine and the neural models are the existing delegated family.
- cross-repo-index: none found; scoring and choice stay in `MEDULLA-DECISION-ENGINE-R910`.
- constitution: none found; the connector depends on the SDK only.
- ecosystem-boundaries: none found; the connector holds a fallback and no ranking.

## Alternatives

- Bundle the weights in the package. Rejected: the newest weights forbid commercial use and a bundle fixes a version.
- Run the pretrained model in the engine. Rejected: the engine has no neural runtime and some hosts lack AVX2.
- Score and rank models in the connector. Rejected: a choice held outside the engine is a second decision path.
- Use the paper results as acceptance. Rejected: the pretraining mix includes public benchmark sets, so only the tenant's own backtest counts.
- Runtime options for the optional model, by licence as read on 2026-12-17: `chronos-bolt-base` (Apache-2.0, about 205M parameters, CPU inference documented), `granite-timeseries-ttm-r2` (Apache-2.0, under 1M parameters, runs CPU-only), `moirai-1.1-R-base` (`cc-by-nc-4.0`, not usable commercially). The manifest of `CONN-DATA-SCIENCE-MCP-R012` allows any of them by digest. Rejected as default: the non-commercial one.

## Review

- Author: the forecasting spec lane
- Reviewer: pending
